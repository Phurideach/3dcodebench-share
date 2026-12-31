"""Condition C: Role-separated 2-agent pipeline (Coder + Reviewer) with local Qwen3-8B (Ollama).

Workflow per category (up to --max-rounds Blender executions):
  1. Coder (stateless per round) generates a complete Blender 5.3 Python script.
  2. Harness runs ast.parse -> run_single.safety_check -> exec_probe.py (headless Blender 5.3).
     Stops immediately if status == "OK" and n_meshes >= 1.
  3. On failure (and if rounds remain), Reviewer (fresh context, equipped with lookup_api)
     inspects the failing code + error, looks up real Blender 5.3 APIs, and returns concise
     fix instructions to Coder for the next round.

All calls' tokens across both roles (prompt_eval_count + eval_count, including thinking tokens)
are summed for fair token-budget comparison against Conditions A, B, and D.

Usage:
  python3 -I src/run_multiagent.py --cats GlowingRocks_seed0 --think --max-rounds 3 --timeout 1200 --out results/pilot_c2_think
"""
import argparse, ast, importlib.util, json, time, urllib.request
from pathlib import Path

SRC = Path(__file__).resolve().parent
ROOT = SRC.parent  # project root: data/, prompts/, 3dcodebench/, results/


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m); return m


rs = load("run_single", SRC / "run_single.py")
ra = load("run_agent", SRC / "run_agent.py")
strip = rs.load_strip()

REVIEWER_SYSTEM = (
    "You are a Blender 5.3 Python API code reviewer and debugger. "
    "Given a 3D modeling task, a failing Blender Python script, and the exact error message from headless Blender 5.3, "
    "identify the root cause and provide concise, accurate fix instructions for the coder.\n"
    "- Call lookup_api(query) to verify real Blender 5.3 class methods, attributes, or changed/removed APIs before recommending a fix.\n"
    "- If the script fails on manual bm.faces.new(...) indexing (ValueError/IndexError) or produces ERR_DEGENERATE (zero area / loose vertices), "
    "tell the coder to replace manual vertex/face index loops with bmesh.ops.create_cube/create_cone/create_uvsphere, bpy.ops.mesh.primitive_*, or modifiers (Solidify, Bevel, Subsurf).\n"
    "- Check for any other Blender 5.3 API errors or violations of the task/system constraints in the script.\n"
    "- Keep your final review concise: list the exact broken lines and the verified replacement code. Do NOT output a full rewritten script."
)

GEOM_REVIEWER_SYSTEM = (
    "You are a Blender 5.3 procedural 3D geometry reviewer. "
    "The provided Blender 5.3 Python script executed without errors, producing a 3D scene. "
    "Compare the script and its mesh statistics (n_meshes, n_verts, n_faces, total_area, bbox) carefully against the natural-language 3D task description.\n"
    "- Identify missing structural parts, flat/2D/thin/disconnected geometry (e.g. a bbox axis near 0), wrong proportions, or lacking geometric detail.\n"
    "- Prefer bmesh.ops.create_cube/create_cone/create_uvsphere, extrusions, and modifiers (Solidify, Bevel, Subsurf) over brittle manual bm.faces.new index loops.\n"
    "- Call lookup_api(query) to verify any Blender 5.3 API class, method, or operator you recommend using.\n"
    "- Keep your final critique concise and actionable: list specific geometric improvements for the coder while keeping the script clean and runnable in Blender 5.3. Do NOT output a full rewritten script."
)

REVIEWER_TOOLS = [ra.TOOLS[0]]  # lookup_api only


def ollama_chat(messages, a, seed_offset, tools=None, think=None, num_predict=None, timeout=None):
    np = a.num_predict if num_predict is None else max(1, int(num_predict))
    to = a.timeout if timeout is None else max(5, int(timeout))
    body = {"model": rs.MODEL, "stream": False, "think": a.think if think is None else think, "messages": messages,
            "options": {"temperature": a.temperature, "seed": a.seed + seed_offset,
                        "num_predict": np, "num_ctx": a.num_ctx}}
    if tools: body["tools"] = tools
    req = urllib.request.Request(rs.OLLAMA, json.dumps(body).encode(), {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=to) as r: return json.load(r)


def rec_call(role, rnd, r, d, tag):
    m = r["message"]
    th = m.get("thinking") or ""
    if th: (d / f"think_{role}_r{rnd}_{tag}.txt").write_text(th)
    return {"role": role, "round": rnd, "tag": tag,
            **{k: r.get(k) for k in ("prompt_eval_count", "eval_count", "total_duration", "done_reason")},
            "thinking_chars": len(th),
            "ctx_full": (r.get("prompt_eval_count") or 0) + (r.get("eval_count") or 0) >= a_ctx(r)}


_CTX = 20480


def a_ctx(_r):
    return _CTX - 8


def rem_budget(calls, a, wall_used):
    used_tok = sum(x.get("eval_count") or 0 for x in calls)
    rem_tok = (a.token_budget - used_tok) if a.token_budget > 0 else a.num_predict
    rem_wall = (a.wall_timeout - wall_used) if a.wall_timeout > 0 else a.timeout
    return rem_tok, rem_wall


def run_reviewer(task, code, err_obj, a, rnd, calls, tlog, d, wall_fn):
    is_ok = (err_obj or {}).get("status") == "OK" and ((err_obj or {}).get("n_meshes") or 0) >= 1
    sys_prompt = GEOM_REVIEWER_SYSTEM if is_ok else REVIEWER_SYSTEM
    if is_ok:
        user = (f"# Task\n{task}\n\n# Working Script (Status: OK)\n```python\n{code}\n```\n\n"
                f"# Blender 5.3 Execution Result\n{json.dumps(err_obj, indent=1)[:2000]}\n\n"
                "Critique the geometry produced by this script against the task description, verify any recommended Blender 5.3 APIs via lookup_api, and provide concise improvement instructions.")
    else:
        user = (f"# Task\n{task}\n\n# Failing Script\n```python\n{code}\n```\n\n"
                f"# Blender 5.3 Execution Result\n{json.dumps(err_obj, indent=1)[:2000]}\n\n"
                "Diagnose the error(s) using lookup_api if needed, then give concise line-level fix instructions.")
    msgs = [{"role": "system", "content": sys_prompt}, {"role": "user", "content": user}]
    for step in range(a.max_review_lookups + 1):
        rem_tok, rem_wall = rem_budget(calls, a, wall_fn())
        if (a.token_budget > 0 and rem_tok <= 0) or (a.wall_timeout > 0 and rem_wall <= 5):
            return ""
        r = ollama_chat(msgs, a, seed_offset=2000 + rnd * 10 + step,
                        tools=REVIEWER_TOOLS if step < a.max_review_lookups else None, think=a.reviewer_think,
                        num_predict=min(a.num_predict, rem_tok), timeout=min(a.timeout, rem_wall))
        calls.append(rec_call("reviewer", rnd, r, d, f"s{step}"))
        m = r["message"]
        tcs = m.get("tool_calls") or []
        if not tcs or step == a.max_review_lookups:
            text = (m.get("content") or "").strip()
            (d / f"review_r{rnd}.txt").write_text(text)
            return text
        msgs.append({"role": "assistant", "content": m.get("content") or "", "tool_calls": tcs})
        for tc in tcs:
            fn, args = tc["function"]["name"], tc["function"].get("arguments") or {}
            q = args.get("query")
            res = ra.lookup(q) if fn == "lookup_api" else f"Unknown tool {fn}"
            tlog.append({"round": rnd, "step": step, "name": fn, "query": q, "result_chars": len(res)})
            msgs.append({"role": "tool", "tool_name": fn, "content": res})
    return ""


def main():
    global _CTX
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["dev", "test"], default="dev")
    ap.add_argument("--cats", nargs="*")
    ap.add_argument("--out", default="results/qwen3-8b_c2")
    ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--num-predict", type=int, default=8192)
    ap.add_argument("--num-ctx", type=int, default=20480)
    ap.add_argument("--token-budget", type=int, default=14000, help="total output token budget across all roles (0=unlimited)")
    ap.add_argument("--wall-timeout", type=int, default=1800, help="total wall-clock budget per category in seconds (default 1800=30m)")
    ap.add_argument("--max-rounds", type=int, default=20)
    ap.add_argument("--max-review-lookups", type=int, default=2)
    ap.add_argument("--think", action="store_true", help="enable think for both coder and reviewer")
    ap.add_argument("--coder-think", action="store_true", help="enable think for coder only")
    ap.add_argument("--reviewer-think", action="store_true", help="enable think for reviewer only")
    ap.add_argument("--step", action="store_true", help="run only 1 round then save state.json and pause")
    ap.add_argument("--refine-after-ok", action="store_true", help="continue geometry refinement via Reviewer+Coder after OK until token budget")
    ap.add_argument("--init-from", help="existing results/<run_dir> to continue from its generated script")
    ap.add_argument("--timeout", type=int, default=1800, help="per-call timeout in seconds")
    a = ap.parse_args()
    a.coder_think = a.think or a.coder_think
    a.reviewer_think = a.think or a.reviewer_think
    _CTX = a.num_ctx
    cats = a.cats or json.load(open(ROOT / "data" / "splits.json"))[a.split]
    rs.require_blender(ra.BLENDER)
    if a.init_from:  # a mistyped folder must not silently become a fresh run
        missing = [c for c in cats if not (ROOT / a.init_from / c / "record.json").exists()]
        if missing: raise SystemExit(f"--init-from {a.init_from}: no record.json for {', '.join(missing)}")
    coder_system = rs.build_system()
    fb_template = (rs.PROMPTS / "multi_turn_feedback_template.txt").read_text()

    for c in cats:
        d = ROOT / a.out / c; d.mkdir(parents=True, exist_ok=True)
        if (d / "record.json").exists(): print("skip", c); continue
        task = (rs.REPO / "benchmark" / "categories" / c / "prompt_description.txt").read_text().strip()
        state_path = d / "state.json"
        if state_path.exists():
            st = json.load(open(state_path))
            start_rnd, calls, tlog, rounds = st["next_rnd"], st["calls"], st["tlog"], st["rounds"]
            last_code, last_err, review_notes, prev_wall = st["last_code"], st["last_err"], st["review_notes"], st["wall_sec"]
            last_ok_code, last_ok_round = st.get("last_ok_code"), st.get("last_ok_round")
        else:
            start_rnd, calls, tlog, rounds, last_code, last_err, review_notes, prev_wall = 0, [], [], [], None, None, "", 0.0
            last_ok_code, last_ok_round = None, None
        passed, stop, t0, paused = bool(last_ok_code), "max_rounds", time.time(), False
        wall_fn = lambda: prev_wall + (time.time() - t0)
        try:
            if a.init_from and not state_path.exists():
                init_dir = ROOT / a.init_from / c
                init_py = init_dir / f"{c}.py"
                if not init_py.exists():
                    print(f"  {c} init: previous run produced no script, starting from scratch", flush=True)
                else:
                    last_code = init_py.read_text()
                    init_err = ra.run_blender(last_code, d, 0)
                    last_err = init_err
                    if init_err.get("status") == "OK" and (init_err.get("n_meshes") or 0) >= 1:
                        passed, last_ok_code, last_ok_round = True, last_code, -1
                    rounds.append({"round": -1, "init_from": a.init_from, "status": init_err.get("status"),
                                   "n_meshes": init_err.get("n_meshes"), "n_verts": init_err.get("n_verts"),
                                   "n_faces": init_err.get("n_faces"), "total_area": init_err.get("total_area"),
                                   "bbox": init_err.get("bbox"),
                                   "error_tail": (init_err.get("error") or "")[-400:]})
                    print(f"  {c} init -> {init_err.get('status')} meshes={init_err.get('n_meshes')} verts={init_err.get('n_verts')} faces={init_err.get('n_faces')} area={init_err.get('total_area')} bbox={init_err.get('bbox')}", flush=True)
                    review_notes = run_reviewer(task, last_code, last_err, a, -1, calls, tlog, d, wall_fn)
                    print(f"  {c} init reviewed ({len(review_notes)} chars, lookups={sum(t['round']==-1 for t in tlog)})", flush=True)
            end_rnd = min(start_rnd + 1, a.max_rounds) if a.step else a.max_rounds
            for rnd in range(start_rnd, end_rnd):
                rem_tok, rem_wall = rem_budget(calls, a, wall_fn())
                if a.token_budget > 0 and rem_tok <= 0:
                    stop = "token_budget"; break
                if a.wall_timeout > 0 and rem_wall <= 5:
                    stop = "wall_timeout"; break
                if last_code is None:
                    coder_user = task
                elif (last_err or {}).get("status") == "OK":
                    coder_user = (
                        f"# Original Task\n\n{task}\n\n"
                        f"# Previous Working Script (status: OK, meshes: {(last_err or {}).get('n_meshes')}, verts: {(last_err or {}).get('n_verts')}, "
                        f"faces: {(last_err or {}).get('n_faces')}, area: {(last_err or {}).get('total_area')}, bbox: {(last_err or {}).get('bbox')})\n\n"
                        f"```python\n{last_code}\n```\n\n"
                        f"# Reviewer Geometry Critique & Improvement Instructions\n\n{review_notes[:2000]}\n\n"
                        "# Your task\n\nImprove the 3D geometry according to the reviewer's instructions while keeping the script runnable without errors in Blender 5.3. "
                        "Output the COMPLETE updated Python script only. Same hard format constraints from the system prompt apply: pure Python source only, no markdown fences, no prose."
                    )
                else:
                    err_txt = (last_err or {}).get("error") or "(no error text recorded)"
                    if len(err_txt) > 3000:
                        err_txt = err_txt[:2100] + "\n\n... [truncated] ...\n\n" + err_txt[-820:]
                    coder_user = (
                        fb_template
                        .replace("{original_task_block}", task)
                        .replace("{prev_code}", last_code)
                        .replace("{status}", str((last_err or {}).get("status")))
                        .replace("{n_meshes}", str((last_err or {}).get("n_meshes") or 0))
                        .replace("{n_views_rendered}", "0")
                        .replace("{attempt_num}", str(rnd + 1))
                        .replace("{max_attempts}", str(a.max_rounds))
                        .replace("{error_text}", err_txt)
                    )
                    if review_notes.strip():
                        coder_user = (coder_user.rstrip()
                                      + f"\n\n# Reviewer Diagnosis & Fix Instructions\n\n{review_notes[:2000]}\n")
                r = ollama_chat([{"role": "system", "content": coder_system}, {"role": "user", "content": coder_user}],
                                a, seed_offset=rnd * 100, think=a.coder_think,
                                num_predict=min(a.num_predict, rem_tok), timeout=min(a.timeout, rem_wall))
                calls.append(rec_call("coder", rnd, r, d, "gen"))
                raw = r["message"].get("content") or ""
                (d / f"coder_raw_r{rnd}.txt").write_text(raw)
                cand = strip(raw)
                if not cand.strip():
                    err_obj = {"status": "PARSE_FAIL", "error": "empty output"}
                    rounds.append({"round": rnd, **err_obj})
                    last_err = err_obj
                else:
                    last_code = cand
                    (d / f"coder_r{rnd}.py").write_text(cand)
                    err_obj = ra.run_blender(cand, d, rnd + 1)
                    rounds.append({"round": rnd, "status": err_obj.get("status"),
                                   "n_meshes": err_obj.get("n_meshes"), "n_verts": err_obj.get("n_verts"),
                                   "n_faces": err_obj.get("n_faces"), "total_area": err_obj.get("total_area"),
                                   "bbox": err_obj.get("bbox"),
                                   "error_tail": (err_obj.get("error") or "")[-400:]})
                    last_err = err_obj
                    print(f"  {c} r{rnd} -> {err_obj.get('status')} meshes={err_obj.get('n_meshes')} verts={err_obj.get('n_verts')} faces={err_obj.get('n_faces')} area={err_obj.get('total_area')} bbox={err_obj.get('bbox')}", flush=True)
                    if err_obj.get("status") == "OK" and (err_obj.get("n_meshes") or 0) >= 1:
                        passed, last_ok_code, last_ok_round = True, cand, rnd
                        if not a.refine_after_ok:
                            stop = "passed"; break
                rem_tok, rem_wall = rem_budget(calls, a, wall_fn())
                if a.token_budget > 0 and rem_tok <= 0:
                    stop = "token_budget"; break
                if a.wall_timeout > 0 and rem_wall <= 5:
                    stop = "wall_timeout"; break
                if rnd < a.max_rounds - 1 and last_code:
                    review_notes = run_reviewer(task, last_code, last_err, a, rnd, calls, tlog, d, wall_fn)
                    print(f"  {c} r{rnd} reviewed ({len(review_notes)} chars, lookups={sum(t['round']==rnd for t in tlog)})", flush=True)
                if a.step and rnd < a.max_rounds - 1:
                    paused = True
                    json.dump({"next_rnd": rnd + 1, "calls": calls, "tlog": tlog, "rounds": rounds,
                               "last_code": last_code, "last_err": last_err, "review_notes": review_notes,
                               "last_ok_code": last_ok_code, "last_ok_round": last_ok_round,
                               "wall_sec": round(wall_fn(), 1)},
                              open(state_path, "w"), indent=1)
                    print(f"STEP_PAUSED {c} finished_round={rnd} next_round={rnd + 1} wall={round(wall_fn(), 1)}s", flush=True)
                    break
        except TimeoutError as e:
            stop = "wall_timeout" if (a.wall_timeout > 0 and wall_fn() >= a.wall_timeout - 10) else "client_timeout"
            calls.append({"role": "unknown", "round": len(rounds), "done_reason": stop,
                          "prompt_eval_count": None, "eval_count": None, "error": repr(e)[:200]})
        if paused: continue
        if state_path.exists(): state_path.unlink()

        final_code, final_src = last_code, "last_round"
        if last_ok_code is not None and ((last_err or {}).get("status") != "OK" or ((last_err or {}).get("n_meshes") or 0) < 1):
            final_code, final_src = last_ok_code, f"last_ok_round_{last_ok_round}"
        status, violations = "TIMEOUT" if stop in ("client_timeout", "wall_timeout") and final_code is None else "PARSE_FAIL", []
        if final_code is not None:
            try:
                ast.parse(final_code)
                v = rs.safety_check(final_code); violations = v
                if v: status = "REJECTED_UNSAFE"; (d / f"{c}.rejected.py").write_text(final_code)
                else: status = "GENERATED"; (d / f"{c}.py").write_text(final_code)
            except SyntaxError:
                status = "PARSE_FAIL"

        rec = {
            "cat": c, "model": rs.MODEL, "condition": "C_2agent(coder+reviewer)" + ("+refine" if a.refine_after_ok else ""),
            "api_docs": str(ra.DOCS_JSON if ra.DOCS_JSON.exists() else ra.INDEX),
            "init_from": a.init_from, "refine_after_ok": a.refine_after_ok, "final_script_source": final_src, "last_ok_round": last_ok_round,
            "think": a.think, "coder_think": a.coder_think, "reviewer_think": a.reviewer_think, "temperature": a.temperature, "seed": a.seed,
            "num_predict": a.num_predict, "num_ctx": a.num_ctx,
            "token_budget": a.token_budget, "wall_timeout": a.wall_timeout,
            "max_rounds": a.max_rounds, "max_review_lookups": a.max_review_lookups,
            "passed": passed, "stop_reason": stop, "status": status, "violations": violations,
            "rounds": rounds, "tool_calls": tlog, "n_lookup": len(tlog), "calls": calls,
            "total_prompt_tokens": sum(x.get("prompt_eval_count") or 0 for x in calls),
            "total_output_tokens": sum(x.get("eval_count") or 0 for x in calls),
            "coder_output_tokens": sum((x.get("eval_count") or 0) for x in calls if x.get("role") == "coder"),
            "reviewer_output_tokens": sum((x.get("eval_count") or 0) for x in calls if x.get("role") == "reviewer"),
            "wall_sec": round(prev_wall + time.time() - t0, 1),
        }
        json.dump(rec, open(d / "record.json", "w"), indent=1)
        print(c, "PASSED" if passed else status, f"rounds={len(rounds)} lookups={len(tlog)} |",
              rec["total_prompt_tokens"], "in", rec["total_output_tokens"], "out", rec["wall_sec"], "s", flush=True)


if __name__ == "__main__":
    main()
