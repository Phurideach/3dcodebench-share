"""Condition B: single-shot + Blender error-feedback retry loop (stateless, repo template) for ONE category.

Each round: execute the script with the repo's core/export_glb.py (Blender, BLENDER env var) -> if it fails,
build the retry prompt from prompts/multi_turn_feedback_template.txt (original task, previous code, status,
error text truncated to 3000 chars head 70% / tail 30% as in core/feedback.py) and call Qwen3-8B again
with a fresh context (no chat history). Stops when a mesh is produced or attempts run out.
Round 0 can be reused from an earlier run_single result (--init-from) so its tokens are carried over, not regenerated.

Usage: python3 src/run_retry.py --cat GlowingRocks_seed0 --out results/pilot_retry [--init-from results/pilot_single]
       [--max-attempts 4] [--num-predict 14000]
"""
import argparse, ast, importlib.util, json, os, re, shutil, subprocess, sys, time
from pathlib import Path

SRC = Path(__file__).resolve().parent
ROOT = SRC.parent  # project root: data/, prompts/, 3dcodebench/, results/
REPO = ROOT / "3dcodebench"
BLENDER = os.environ.get("BLENDER", "/Applications/Blender.app/Contents/MacOS/Blender")


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m); return m


rs = load("run_single", SRC / "run_single.py")
strip = rs.load_strip()


def truncate(text, max_chars=3000, head_frac=0.7):
    text = (text or "").rstrip()
    if not text: return "(no error text recorded)"
    if len(text) <= max_chars: return text
    head = int(max_chars * head_frac); tail = max_chars - head - 80
    return f"{text[:head]}\n\n... [truncated {len(text) - head - tail} chars] ...\n\n{text[-tail:]}"


def clean_error(err):
    """Drop the exporter's own traceback frames (they are not the model's bug)."""
    lines, out, skip = (err or "").splitlines(), [], 0
    for ln in lines:
        if skip:
            skip -= 1
            if ln.startswith("    "): continue
            skip = 0
        if ("export_glb.py" in ln or "runpy" in ln) and ln.lstrip().startswith("File"):
            skip = 2; continue
        out.append(ln)
    return "\n".join(out)


def execute(results_root, model, cat):
    d = results_root / model / cat
    shutil.rmtree(d / "glb", ignore_errors=True)  # exporter skips instances that already have a log
    subprocess.run([sys.executable, str(REPO / "core" / "export_glb.py"), "--model", model, "--results-root",
                    str(results_root), "--instances", cat], env={**os.environ, "BLENDER": BLENDER},
                   capture_output=True, text=True, timeout=600)
    try: return json.load(open(d / "glb" / "export_log.json"))
    except Exception as e: return {"status": "NO_LOG", "n_meshes": 0, "error": str(e)}


def gen(system, user, a, tag, calls, d):
    """Call the model with parse resamples; returns (code or None, truncated flag)."""
    for k in range(rs.PARSE_RETRIES + 1):
        r = rs.chat(system, user, a.temperature, a.seed + 1000 * tag + k, a.num_predict, a.num_ctx, a.think)
        text = r["message"]["content"]
        calls.append({"round": tag, **{x: r.get(x) for x in ("prompt_eval_count", "eval_count", "total_duration", "done_reason")},
                      "thinking_chars": len(r["message"].get("thinking") or ""),
                      "ctx_full": (r.get("prompt_eval_count") or 0) + (r.get("eval_count") or 0) >= a.num_ctx - 8})
        (d / f"raw_round{tag}_{k}.txt").write_text(text)
        if r["message"].get("thinking"): (d / f"think_round{tag}_{k}.txt").write_text(r["message"]["thinking"])
        cand = strip(text)
        try: ast.parse(cand); return cand, r.get("done_reason") == "length"
        except SyntaxError: continue
    return None, False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cat", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--init-from"); ap.add_argument("--max-attempts", type=int, default=4)
    ap.add_argument("--temperature", type=float, default=0.7); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--num-predict", type=int, default=14000); ap.add_argument("--num-ctx", type=int, default=20480)
    ap.add_argument("--think", action="store_true", help="Ollama think=true (reasoning tokens count toward num_predict)")
    ap.add_argument("--api-reference", nargs="?", const=str(REPO / "prompts" / "blender_5_api_reference.txt"),
                    help="append the repo's Blender 5 API reference to the system prompt (default file if no path given)")
    a = ap.parse_args()
    out_root = (ROOT / a.out).resolve(); model = out_root.name; results_root = out_root.parent
    cat = a.cat; d = out_root / cat; d.mkdir(parents=True, exist_ok=True)
    system = rs.build_system(a.api_reference)
    template = (rs.PROMPTS / "multi_turn_feedback_template.txt").read_text()
    task = (REPO / "benchmark" / "categories" / cat / "prompt_description.txt").read_text().strip()
    done = d / "record.json"
    if done.exists() and "cat" in json.load(open(done)):  # only a finished run has "cat"
        print("skip", cat); return
    rs.require_blender(BLENDER)
    calls, rounds, code = [], [], None
    t0 = time.time()
    if a.init_from:
        src = (ROOT / a.init_from / cat)
        rec0 = json.load(open(src / "record.json")); code = (src / f"{cat}.py").read_text()
        calls += [{"round": 0, **c, "reused_from": a.init_from} for c in rec0["calls"]]
        trunc = any(c.get("done_reason") == "length" for c in rec0["calls"])
    else:
        code, trunc = gen(system, task, a, 0, calls, d)
    for attempt in range(1, a.max_attempts + 1):
        if code is None: rounds.append({"attempt": attempt, "status": "PARSE_FAIL"}); break
        v = rs.safety_check(code)
        if v:
            (d / f"{cat}.round{attempt - 1}.rejected.py").write_text(code)
            rounds.append({"attempt": attempt, "status": "REJECTED_UNSAFE", "violations": v}); break
        (d / f"{cat}.py").write_text(code); (d / f"{cat}.round{attempt - 1}.py").write_text(code)
        log = execute(results_root, model, cat)
        if log.get("status") == "NO_LOG":  # the exporter itself failed: not the model's fault, do not retry on it
            raise SystemExit(f"export_glb.py produced no log: {log.get('error')}")
        ok = log.get("status") == "OK" or (log.get("n_meshes") or 0) >= 1 and log.get("status") in (None, "OK")
        rounds.append({"attempt": attempt, "truncated_output": trunc, "status": log.get("status"),
                       "n_meshes": log.get("n_meshes"), "error_tail": clean_error(log.get("error"))[-500:]})
        print("attempt", attempt, log.get("status"), log.get("n_meshes"), flush=True)
        json.dump({"rounds": rounds, "calls": calls}, open(d / "record.json", "w"), indent=1)
        if ok: break
        if attempt == a.max_attempts: break
        user = (template.replace("{original_task_block}", task).replace("{prev_code}", code)
                .replace("{status}", str(log.get("status"))).replace("{n_meshes}", str(log.get("n_meshes") or 0))
                .replace("{n_views_rendered}", "0").replace("{attempt_num}", str(attempt + 1))
                .replace("{max_attempts}", str(a.max_attempts)).replace("{error_text}", truncate(clean_error(log.get("error")))))
        code, trunc = gen(system, user, a, attempt, calls, d)
    passed = bool(rounds) and rounds[-1].get("status") == "OK"
    rec = {"cat": cat, "model": rs.MODEL, "think": a.think, "api_reference": a.api_reference,
           "temperature": a.temperature, "seed": a.seed,
           "num_predict": a.num_predict, "num_ctx": a.num_ctx, "max_attempts": a.max_attempts, "passed": passed,
           "rounds": rounds, "calls": calls,
           "total_prompt_tokens": sum(c.get("prompt_eval_count") or 0 for c in calls),
           "total_output_tokens": sum(c.get("eval_count") or 0 for c in calls),
           "wall_sec_this_run": round(time.time() - t0, 1)}
    json.dump(rec, open(d / "record.json", "w"), indent=1)
    print("DONE passed =", passed, "tokens in/out", rec["total_prompt_tokens"], rec["total_output_tokens"], flush=True)


if __name__ == "__main__":
    main()
