"""Condition AG: Qwen3-8B with two tools in ONE conversation (agent-style, like the paper's coding-agent regime but local):
  lookup_api(query)  - names of real members of bmesh/mathutils classes (our generated index) + the repo's API reference sections
  run_blender(code)  - executes a script in headless Blender 5.3 and returns status / mesh count / error tail
The model iterates until it answers with a final script (no tool call) or the tool-round / context limit is hit.
Safety: code passed to run_blender goes through run_single.safety_check first; rejected code is never executed.
The final script is re-checked independently with core/export_glb.py afterwards (same as every other condition).
Usage: python3 -I src/run_agent.py --cats GlowingRocks_seed0 --out results/pilot_agent [--max-tool-rounds 6] [--num-predict 4096]
"""
import argparse, ast, json, os, re, secrets, subprocess, tempfile, time, urllib.request, importlib.util
from pathlib import Path

SRC = Path(__file__).resolve().parent
ROOT = SRC.parent  # project root: data/, prompts/, 3dcodebench/, results/
spec = importlib.util.spec_from_file_location("run_single", SRC / "run_single.py")
rs = importlib.util.module_from_spec(spec); spec.loader.exec_module(rs)
BLENDER = os.environ.get("BLENDER", "/Applications/Blender.app/Contents/MacOS/Blender")
DOCS_JSON = ROOT / "prompts" / "blender_5_3_api_docs.json"
INDEX = ROOT / "prompts" / "blender_5_3_api_index_full.txt"
REPO_DOC = rs.REPO / "prompts" / "blender_5_api_reference.txt"

NOTE = ("\n\n# Tools (mandatory)\n"
        "Note: The 'Python source code only' format rule above applies ONLY to your final answer (when you make no tool call). "
        "While working, you MUST use these tools:\n"
        "- lookup_api(query): look up Blender 5.3 API classes, methods, signatures, and docstrings (e.g. 'ClassName', 'ClassName.method', or 'module.func').\n"
        "- run_blender(code): run a complete script in headless Blender 5.3 and read the result (status, mesh count, error).\n"
        "You MUST call run_blender(code) to test your script and confirm it succeeds (status OK) before returning your final answer. "
        "If run_blender returns an error or REJECTED_UNSAFE, fix the reported issue (use lookup_api if needed) and call run_blender again. "
        "Only when run_blender succeeds, return the complete Python script only, in the format required above, with no tool call.\n")


def entries():
    """Load Blender 5.3 API docs JSON (with docstrings/signatures) + repo-doc sections."""
    out = []
    if DOCS_JSON.exists():
        data = json.load(open(DOCS_JSON))
        for e in data.get("entries", []):
            out.append((e["key"], e.get("fqn", e["key"]), e["body"]))
    else:
        sec = ""
        for ln in INDEX.read_text().splitlines():
            if ln.startswith("## "): sec = ln.lstrip("# ").strip(); continue
            if ln.startswith("#") or not ln.strip(): continue
            if ":" in ln:
                k = ln.split(":")[0].strip()[:80]
                out.append((k, k, ln))
            else:
                out.append((sec[:80], sec[:80], f"{sec}: {ln}"))
    head, buf = "repo-doc", []
    for ln in REPO_DOC.read_text().splitlines():
        if re.match(r"#{1,2} ", ln):
            if buf: out.append((head, head, "\n".join(buf)))
            head, buf = ln.lstrip("# ").strip(), [ln]
        else: buf.append(ln)
    if buf: out.append((head, head, "\n".join(buf)))
    return out


ENTRIES = entries()
STOPWORDS = {"bpy", "types", "data", "ops", "context", "blender", "api", "method", "function", "parameters", "params"}


def lookup(query):
    raw = (query or "").strip().lower()
    if not raw: return "Empty query."
    parts = [p for p in re.split(r"[.\s/()]+", raw) if p]
    last = parts[-1] if parts else ""
    last2 = ".".join(parts[-2:]) if len(parts) >= 2 else last
    all_words = [w for w in re.findall(r"[a-z0-9_]+", raw) if len(w) > 2]
    q = [w for w in all_words if w not in STOPWORDS] or all_words
    if not q: return "Empty query."
    def score(e):
        k, fqn, body = e[0].lower(), e[1].lower(), e[2].lower()
        s = 0
        if k == raw or fqn == raw or k == last2 or fqn.endswith("." + last2): s += 200
        elif k == last or fqn.endswith("." + last): s += 120
        elif last2 and last2 in fqn: s += 50
        elif last and last in k: s += 25
        s += sum(12 * (w in k or w in fqn) + (w in body) for w in q)
        return s
    scored = [(score(e), e) for e in ENTRIES]
    top = [e for sc, e in sorted(scored, key=lambda x: -x[0]) if sc > 0][:4]
    return "\n\n---\n\n".join(b for _, _, b in top)[:3500] if top else "No match."


def run_blender(code, workdir, n):
    try: ast.parse(code)
    except SyntaxError as e: return {"status": "SYNTAX_ERROR", "error": str(e)}
    v = rs.safety_check(code)
    if v: return {"status": "REJECTED_UNSAFE", "error": "not executed; disallowed: " + ", ".join(v)[:300]}
    p = workdir / f"agent_run_{n}.py"; p.write_text(code)
    tag = "PROBE-" + secrets.token_hex(8)  # the script cannot guess it, so it cannot fake a result
    try:
        r = subprocess.run([BLENDER, "-b", "--factory-startup", "-P", str(SRC / "exec_probe.py"), "--", str(p), tag],
                           capture_output=True, text=True, timeout=120, cwd=tempfile.mkdtemp())
    except subprocess.TimeoutExpired: return {"status": "ERR_TIMEOUT", "error": "script did not finish in 120 s"}
    m = re.search(rf"^{tag} (.*)$", r.stdout, re.M)
    return json.loads(m.group(1)) if m else {"status": "ERR_EXEC", "error": (r.stderr or r.stdout)[-800:]}


TOOLS = [
    {"type": "function", "function": {"name": "lookup_api", "description": "Look up real members of a Blender API class or topic.",
     "parameters": {"type": "object", "properties": {"query": {"type": "string", "description": "class or topic name"}}, "required": ["query"]}}},
    {"type": "function", "function": {"name": "run_blender", "description": "Run a complete script in headless Blender 5.3; returns status, mesh count, error.",
     "parameters": {"type": "object", "properties": {"code": {"type": "string", "description": "complete Python script"}}, "required": ["code"]}}}]


def chat(msgs, a, rnd=0):
    body = {"model": rs.MODEL, "stream": False, "think": a.think, "tools": TOOLS, "messages": msgs,
            "options": {"temperature": a.temperature, "seed": a.seed + rnd, "num_predict": a.num_predict, "num_ctx": a.num_ctx}}
    req = urllib.request.Request(rs.OLLAMA, json.dumps(body).encode(), {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=a.timeout) as r: return json.load(r)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["dev", "test"], default="dev"); ap.add_argument("--cats", nargs="*")
    ap.add_argument("--out", default="results/qwen3-8b_agent"); ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--seed", type=int, default=0); ap.add_argument("--num-predict", type=int, default=4096)
    ap.add_argument("--num-ctx", type=int, default=20480); ap.add_argument("--max-tool-rounds", type=int, default=6)
    ap.add_argument("--think", action="store_true")
    ap.add_argument("--timeout", type=int, default=600)
    a = ap.parse_args()
    cats = a.cats or json.load(open(ROOT / "data" / "splits.json"))[a.split]
    rs.require_blender(BLENDER)
    system = rs.build_system().rstrip() + NOTE
    strip = rs.load_strip()
    for c in cats:
        d = ROOT / a.out / c; d.mkdir(parents=True, exist_ok=True)
        if (d / "record.json").exists(): print("skip", c); continue
        task = (rs.REPO / "benchmark" / "categories" / c / "prompt_description.txt").read_text().strip()
        msgs = [{"role": "system", "content": system}, {"role": "user", "content": task}]
        calls, tlog, final, last_code, stop, t0, nrun = [], [], "", None, "answered", time.time(), 0
        try:
            for rnd in range(a.max_tool_rounds + 1):
                if calls and (calls[-1]["prompt_eval_count"] or 0) + calls[-1]["eval_count"] + a.num_predict > a.num_ctx:
                    stop = "context_limit"; break
                r = chat(msgs, a, rnd); m = r["message"]
                calls.append({k: r.get(k) for k in ("prompt_eval_count", "eval_count", "total_duration", "done_reason")})
                calls[-1]["thinking_chars"] = len(m.get("thinking") or "")
                if m.get("thinking"): (d / f"think_round{rnd}.txt").write_text(m["thinking"])
                tcs = m.get("tool_calls") or []
                if not tcs:
                    if nrun == 0 and rnd < a.max_tool_rounds:
                        msgs.append({"role": "assistant", "content": m.get("content") or ""})
                        msgs.append({"role": "user", "content": "You have not tested your script yet. Call run_blender(code) now to verify it runs without errors."})
                        continue
                    final = m.get("content") or ""; break
                if rnd == a.max_tool_rounds:
                    for tc in tcs:
                        if tc["function"]["name"] == "run_blender":
                            cand = strip((tc["function"].get("arguments") or {}).get("code") or "")
                            if cand.strip(): last_code = cand
                    stop = "tool_round_limit"; break
                msgs.append({"role": "assistant", "content": m.get("content") or "", "tool_calls": tcs})
                for tc in tcs:
                    fn, args = tc["function"]["name"], tc["function"].get("arguments") or {}
                    if fn == "lookup_api": res = lookup(args.get("query")); info = {"query": args.get("query")}
                    elif fn == "run_blender":
                        code = strip(args.get("code") or ""); nrun += 1; last_code = code
                        o = run_blender(code, d, nrun); res = json.dumps(o)[:1800]; info = {"status": o.get("status")}
                    else: res = f"Unknown tool {fn}"; info = {}
                    tlog.append({"round": rnd, "name": fn, **info, "result_chars": len(res)})
                    msgs.append({"role": "tool", "tool_name": fn, "content": res})
        except TimeoutError: stop = "client_timeout"; calls.append({"prompt_eval_count": None, "eval_count": None, "done_reason": "client_timeout"})
        json.dump(msgs, open(d / "messages.json", "w"), indent=1)
        (d / "raw_final.txt").write_text(final)
        code, src = None, None
        for cand, name in ((final, "final_answer"), (last_code or "", "last_run_blender_code")):
            try:
                x = strip(cand)
                if not x.strip(): continue
                ast.parse(x); code, src = x, name; break
            except SyntaxError: continue
            except Exception: continue
        rec = {"cat": c, "model": rs.MODEL, "condition": "agent(lookup_api+run_blender)", "think": a.think, "temperature": a.temperature,
               "seed": a.seed, "num_predict": a.num_predict, "num_ctx": a.num_ctx, "max_tool_rounds": a.max_tool_rounds,
               "stop_reason": stop, "tool_calls": tlog, "n_lookup": sum(t["name"] == "lookup_api" for t in tlog),
               "n_run_blender": sum(t["name"] == "run_blender" for t in tlog), "script_source": src, "calls": calls,
               "total_prompt_tokens": sum(x["prompt_eval_count"] or 0 for x in calls), "total_output_tokens": sum(x["eval_count"] or 0 for x in calls),
               "wall_sec": round(time.time() - t0, 1), "status": None, "violations": []}
        if code is None: rec["status"] = "TIMEOUT" if stop == "client_timeout" else "PARSE_FAIL"
        else:
            v = rs.safety_check(code); rec["violations"] = v
            if v: rec["status"] = "REJECTED_UNSAFE"; (d / f"{c}.rejected.py").write_text(code)
            else: rec["status"] = "GENERATED"; (d / f"{c}.py").write_text(code)
        json.dump(rec, open(d / "record.json", "w"), indent=1)
        print(c, rec["status"], "lookup", rec["n_lookup"], "run_blender", rec["n_run_blender"], "|", rec["total_prompt_tokens"], "in", rec["total_output_tokens"], "out", rec["wall_sec"], "s", "stop:", stop, flush=True)


if __name__ == "__main__":
    main()
