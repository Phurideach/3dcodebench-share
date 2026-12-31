"""Single-shot text-to-3D generation with local Qwen3-8B (Ollama) on 3DCodeBench categories.

Condition A (single): one call, system prompt + prompt_description.txt from the repo, no feedback loop.
Mirrors the repo's text_to_3d setup: user content = prompt_description.txt, no API reference doc,
fence/prose stripping with the repo's own strip_code_fence, up to PARSE_RETRIES resamples if the
output does not parse (all calls' tokens are summed).

Deviation from the repo (safety): generated code is statically checked before it is written to disk
for execution; scripts that import outside the allowed list or use file/process/network calls are
saved as <inst>.rejected.py (never executed) and scored as failures.

Usage: python3 -I src/run_single.py --split dev [--cats Fork_seed0 ...] [--out results/qwen3-8b_single]
Then execute + export GLB with the repo's core/export_glb.py (BLENDER env var, see README.md).
"""
import argparse, ast, importlib.util, json, re, shutil, sys, threading, time, urllib.error, urllib.request
from pathlib import Path

SRC = Path(__file__).resolve().parent
ROOT = SRC.parent  # project root: data/, prompts/, 3dcodebench/, results/
REPO = ROOT / "3dcodebench"
PROMPTS = ROOT / "prompts"  # repo prompts with environment facts changed to ours (Blender 5.3, no scipy); see NOTICE.md
MODEL, OLLAMA = "qwen3:8b", "http://localhost:11434/api/chat"
PARSE_RETRIES = 3
ALLOWED_IMPORTS = {"bpy", "bmesh", "mathutils", "math", "random", "itertools", "collections", "functools",
                   "dataclasses", "enum", "typing", "numpy"}
# Best-effort static filter, NOT a sandbox: Python can always be obfuscated around a check like this.
FORBIDDEN_NAMES = {"open", "exec", "eval", "compile", "__import__", "input", "breakpoint", "globals", "vars", "__builtins__"}
FORBIDDEN_ATTRS = {"open", "save", "savez", "savez_compressed", "savetxt", "tofile", "fromfile", "load", "loadtxt",
                   "genfromtxt", "memmap", "open_memmap", "ctypeslib", "DataSource", "execfile", "as_module"}
FORBIDDEN_PATTERN = re.compile(
    r"bpy\.ops\.wm\.(save|open|quit|link|append|read_homefile|path_open|url_open|\w+_(export|import))"
    r"|bpy\.ops\.(render|script|export|import_|image|file|preferences|text)"
    r"|bpy\.app\.(handlers|timers)|bpy\.data\.libraries|os\.system|\.popen|sys\.exit")


def load_strip():
    spec = importlib.util.spec_from_file_location("inputs", REPO / "core" / "inputs.py")
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    return m.strip_code_fence


def _bad_attr(name):
    return name.startswith("_") or name in FORBIDDEN_ATTRS or name.startswith("save_")


def safety_check(code):
    """Return list of violations (empty = ok)."""
    bad = []
    tree = ast.parse(code)
    getattr_calls = set()
    for n in ast.walk(tree):
        if isinstance(n, ast.Import):
            bad += [f"import {a.name}" for a in n.names if a.name.split(".")[0] not in ALLOWED_IMPORTS]
        elif isinstance(n, ast.ImportFrom):
            if (n.module or "").split(".")[0] not in ALLOWED_IMPORTS: bad.append(f"from {n.module} import")
            bad += [f"from {n.module} import {a.name}" for a in n.names if a.name == "*" or _bad_attr(a.name)]
        elif isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id == "getattr":
            getattr_calls.add(n.func)  # allowed only with a harmless literal attribute name
            k = n.args[1] if len(n.args) > 1 else None
            if not (isinstance(k, ast.Constant) and isinstance(k.value, str) and not _bad_attr(k.value)):
                bad.append("getattr with unsafe or computed name")
        elif isinstance(n, ast.Name) and (n.id in FORBIDDEN_NAMES or (n.id == "getattr" and n not in getattr_calls)):
            bad.append(f"name {n.id}")
        elif isinstance(n, ast.Attribute) and _bad_attr(n.attr) and n.attr not in ("__init__", "__name__"):
            bad.append(f"attribute .{n.attr}")
    bad += [f"pattern {m.group(0)}" for m in FORBIDDEN_PATTERN.finditer(code)]
    return bad


def require_blender(path):
    """Stop before spending any model tokens if Blender is not where we expect it."""
    if not shutil.which(path):
        raise SystemExit(f"Blender not found at {path!r}: set the BLENDER environment variable to the full path")


def build_system(api_reference=None):
    """System prompt; optional API reference appended exactly as the repo does (core/runner.py lines 851-857)."""
    system = (PROMPTS / "text_to_3d_system_prompt.txt").read_text()
    if api_reference:
        system = (system.rstrip()
                  + "\n\n# === Auxiliary Blender 5.0 API reference (read before emitting code) ===\n\n"
                  + Path(api_reference).read_text().rstrip() + "\n")
    return system


def post(body, timeout):
    """POST to Ollama. Setup mistakes stop the run with a readable message; timeouts still raise TimeoutError."""
    req = urllib.request.Request(OLLAMA, json.dumps(body).encode(), {"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r: return json.load(r)
    except urllib.error.HTTPError as e:
        raise SystemExit(f"Ollama error {e.code}: {e.read().decode(errors='replace')[:300]}")
    except urllib.error.URLError as e:
        if isinstance(e.reason, TimeoutError): raise e.reason
        raise SystemExit(f"Cannot reach Ollama at {OLLAMA}: open the Ollama app or run `ollama serve` ({e.reason})")


def chat(system, user, temperature, seed, num_predict, num_ctx, think=False):
    body = {"model": MODEL, "stream": False, "think": think,
            "options": {"temperature": temperature, "seed": seed, "num_predict": num_predict, "num_ctx": num_ctx},
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}]}
    done, t0 = threading.Event(), time.time()
    def tick():  # progress only; does not touch the request
        while not done.wait(5): print(f"  waiting for model... {time.time() - t0:.0f} s", flush=True)
    threading.Thread(target=tick, daemon=True).start()
    try:
        return post(body, 1800)
    finally: done.set()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["dev", "test"], default="dev")
    ap.add_argument("--cats", nargs="*")
    ap.add_argument("--out", default="results/qwen3-8b_single")
    ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--num-predict", type=int, default=14000)
    ap.add_argument("--num-ctx", type=int, default=20480)
    ap.add_argument("--think", action="store_true", help="Ollama think=true (reasoning tokens count toward num_predict)")
    ap.add_argument("--api-reference", nargs="?", const=str(REPO / "prompts" / "blender_5_api_reference.txt"),
                    help="append the repo's Blender 5 API reference to the system prompt (default file if no path given)")
    a = ap.parse_args()
    cats = a.cats or json.load(open(ROOT / "data" / "splits.json"))[a.split]
    system = build_system(a.api_reference)
    strip = load_strip()
    for c in cats:
        d = ROOT / a.out / c; d.mkdir(parents=True, exist_ok=True)
        if (d / "record.json").exists(): print("skip", c); continue
        user = (REPO / "benchmark" / "categories" / c / "prompt_description.txt").read_text().strip()
        calls, code, t0, timed_out = [], None, time.time(), False
        for attempt in range(PARSE_RETRIES + 1):
            try: r = chat(system, user, a.temperature, a.seed + attempt, a.num_predict, a.num_ctx, a.think)
            except TimeoutError as e:  # waited >1800 s: record it. Connection errors (Ollama not running) stop the run, no record
                calls.append({"prompt_eval_count": None, "eval_count": None, "done_reason": "client_timeout", "error": repr(e)[:200]})
                timed_out = True; break
            text = r["message"]["content"]
            calls.append({k: r.get(k) for k in ("prompt_eval_count", "eval_count", "total_duration", "done_reason")})
            calls[-1]["thinking_chars"] = len(r["message"].get("thinking") or "")
            calls[-1]["ctx_full"] = (r.get("prompt_eval_count") or 0) + (r.get("eval_count") or 0) >= a.num_ctx - 8  # Ollama silently drops old tokens when the window is full
            (d / f"raw_{attempt}.txt").write_text(text)
            if r["message"].get("thinking"): (d / f"think_{attempt}.txt").write_text(r["message"]["thinking"])
            cand = strip(text)
            try: ast.parse(cand); code = cand; break
            except SyntaxError: continue
        rec = {"cat": c, "model": MODEL, "think": a.think, "api_reference": a.api_reference,
               "temperature": a.temperature, "seed": a.seed,
               "num_predict": a.num_predict, "num_ctx": a.num_ctx, "calls": calls,
               "truncated": calls[-1]["done_reason"] == "length",  # GENERATED can still be a cut-off script
               "total_prompt_tokens": sum(x["prompt_eval_count"] or 0 for x in calls),
               "total_output_tokens": sum(x["eval_count"] or 0 for x in calls),
               "wall_sec": round(time.time() - t0, 1), "status": None, "violations": []}
        if timed_out: rec["status"] = "TIMEOUT"
        elif code is None: rec["status"] = "PARSE_FAIL"
        else:
            v = safety_check(code); rec["violations"] = v
            if v: rec["status"] = "REJECTED_UNSAFE"; (d / f"{c}.rejected.py").write_text(code)
            else: rec["status"] = "GENERATED"; (d / f"{c}.py").write_text(code)
        json.dump(rec, open(d / "record.json", "w"), indent=1)
        print(c, rec["status"], rec["total_output_tokens"], "out tok", rec["wall_sec"], "s", flush=True)


if __name__ == "__main__":
    main()
