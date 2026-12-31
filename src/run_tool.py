"""Condition A2: single-shot where Qwen3-8B may call a `lookup_api` tool (Ollama tool calling) that returns
sections of the repo's blender_5_api_reference.txt instead of having the whole doc in the prompt.

The only text we add to the repo's system prompt is TOOL_NOTE below (ours, not the paper's; log it in the thesis).
The model may call the tool up to --max-tool-rounds times, then must answer with the script. All calls' tokens
(prompt_eval_count + eval_count) are summed. Same safety check / fence stripping as run_single.py.

Usage: python3 -I src/run_tool.py --cats GlowingRocks_seed0 --out results/pilot_tool [--num-predict 14000]
"""
import argparse, ast, json, re, time, urllib.request
from pathlib import Path
import importlib.util

SRC = Path(__file__).resolve().parent
ROOT = SRC.parent  # project root: data/, prompts/, 3dcodebench/, results/
spec = importlib.util.spec_from_file_location("run_single", SRC / "run_single.py")
rs = importlib.util.module_from_spec(spec); spec.loader.exec_module(rs)
REPO = rs.REPO
import os
DOC = Path(os.environ.get("API_DOC") or REPO / "prompts" / "blender_5_api_reference.txt")  # API_DOC=prompts/blender_5_3_api_index.txt uses our generated index
MAX_RESULT_CHARS = 4000

TOOL_NOTE = ("\n\n# Tool\nYou can call the function lookup_api(query) to read the Blender 5.3 API reference "
             "before writing code. Use it if you are unsure whether an API exists or how it is called in 5.3. "
             "Your final answer must still be the Python script only, in the format required above.\n")

TOOL_NOTE_REQUIRED = ("\n\n# Tool (mandatory)\nBefore you write any code you MUST call the function lookup_api(query) at least once, "
                      "with a query naming an API, class or topic you plan to use in your script. "
                      "Read the result, then write the script. "
                      "Your final answer must still be the Python script only, in the format required above.\n")


def sections(text):
    """Split the reference on markdown headings (levels 1-2) -> list of (heading, body)."""
    out, head, buf = [], "preamble", []
    for ln in text.splitlines():
        if re.match(r"#{1,2} ", ln):
            out.append((head, "\n".join(buf))); head, buf = ln.lstrip("# ").strip(), [ln]
        else: buf.append(ln)
    out.append((head, "\n".join(buf)))
    return [(h, b) for h, b in out if b.strip()]


SECS = sections(DOC.read_text())


def lookup(query):
    q = [w for w in re.findall(r"[a-z0-9]+", (query or "").lower()) if len(w) > 2]  # split snake_case / dotted names
    if not q: return "Empty query. Section titles: " + "; ".join(h for h, _ in SECS)
    scored = sorted(((sum(w in (h + b).lower() for w in q), h, b) for h, b in SECS), key=lambda x: -x[0])
    hits = [(h, b) for s, h, b in scored if s > 0][:2]
    if not hits: return "No match. Section titles: " + "; ".join(h for h, _ in SECS)
    return "\n\n".join(b for _, b in hits)[:MAX_RESULT_CHARS]


TOOLS = [{"type": "function", "function": {
    "name": "lookup_api",
    "description": "Search the Blender 5.3 Python API reference (removed/changed APIs, behaviour changes). "
                   "Sections: " + "; ".join(h for h, _ in SECS if len(h) < 70)[:1500],
    "parameters": {"type": "object", "properties": {"query": {"type": "string",
                   "description": "API name or topic, e.g. 'active_object' or 'bmesh'"}}, "required": ["query"]}}}]


def chat(messages, a):
    body = {"model": rs.MODEL, "stream": False, "think": a.think, "tools": TOOLS, "messages": messages,
            "options": {"temperature": a.temperature, "seed": a.seed, "num_predict": a.num_predict, "num_ctx": a.num_ctx}}
    req = urllib.request.Request(rs.OLLAMA, json.dumps(body).encode(), {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=1800) as r: return json.load(r)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["dev", "test"], default="dev"); ap.add_argument("--cats", nargs="*")
    ap.add_argument("--out", default="results/qwen3-8b_tool"); ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--seed", type=int, default=0); ap.add_argument("--num-predict", type=int, default=14000)
    ap.add_argument("--num-ctx", type=int, default=20480); ap.add_argument("--max-tool-rounds", type=int, default=4)
    ap.add_argument("--think", action="store_true")
    ap.add_argument("--require-tool", action="store_true", help="mandatory-call wording (our addition) instead of optional")
    a = ap.parse_args()
    cats = a.cats or json.load(open(ROOT / "data" / "splits.json"))[a.split]
    system = rs.build_system().rstrip() + (TOOL_NOTE_REQUIRED if a.require_tool else TOOL_NOTE)
    strip = rs.load_strip()
    for c in cats:
        d = ROOT / a.out / c; d.mkdir(parents=True, exist_ok=True)
        if (d / "record.json").exists(): print("skip", c); continue
        task = (REPO / "benchmark" / "categories" / c / "prompt_description.txt").read_text().strip()
        msgs = [{"role": "system", "content": system}, {"role": "user", "content": task}]
        calls, tool_log, text, t0 = [], [], "", time.time()
        for rnd in range(a.max_tool_rounds + 1):
            r = chat(msgs, a); m = r["message"]
            calls.append({k: r.get(k) for k in ("prompt_eval_count", "eval_count", "total_duration", "done_reason")})
            calls[-1]["ctx_full"] = (r.get("prompt_eval_count") or 0) + (r.get("eval_count") or 0) >= a.num_ctx - 8
            tcs = m.get("tool_calls") or []
            if not tcs or rnd == a.max_tool_rounds: text = m.get("content") or ""; break
            msgs.append({"role": "assistant", "content": m.get("content") or "", "tool_calls": tcs})
            for tc in tcs:
                fn = tc["function"]["name"]; args = tc["function"].get("arguments") or {}
                res = lookup(args.get("query")) if fn == "lookup_api" else f"Unknown tool {fn}"
                tool_log.append({"round": rnd, "name": fn, "args": args, "result_chars": len(res)})
                msgs.append({"role": "tool", "tool_name": fn, "content": res})
        (d / "raw_final.txt").write_text(text)
        json.dump(msgs, open(d / "messages.json", "w"), indent=1)
        code = None
        try: cand = strip(text); ast.parse(cand); code = cand
        except SyntaxError: pass
        rec = {"cat": c, "model": rs.MODEL, "condition": "single+lookup_api_tool", "doc": str(DOC), "require_tool": a.require_tool, "think": a.think,
               "temperature": a.temperature, "seed": a.seed, "num_predict": a.num_predict, "num_ctx": a.num_ctx,
               "max_tool_rounds": a.max_tool_rounds, "tool_calls": tool_log, "n_tool_calls": len(tool_log),
               "calls": calls, "truncated": calls[-1]["done_reason"] == "length",
               "total_prompt_tokens": sum(x["prompt_eval_count"] or 0 for x in calls),
               "total_output_tokens": sum(x["eval_count"] or 0 for x in calls),
               "wall_sec": round(time.time() - t0, 1), "status": None, "violations": []}
        if code is None: rec["status"] = "PARSE_FAIL"
        else:
            v = rs.safety_check(code); rec["violations"] = v
            if v: rec["status"] = "REJECTED_UNSAFE"; (d / f"{c}.rejected.py").write_text(code)
            else: rec["status"] = "GENERATED"; (d / f"{c}.py").write_text(code)
        json.dump(rec, open(d / "record.json", "w"), indent=1)
        print(c, rec["status"], "tool calls", len(tool_log), "|", rec["total_prompt_tokens"], "in", rec["total_output_tokens"], "out", rec["wall_sec"], "s", flush=True)


if __name__ == "__main__":
    main()
