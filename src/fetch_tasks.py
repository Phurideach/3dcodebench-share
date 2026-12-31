"""Download the task prompts for splits.json (plus the GlowingRocks pilot) into 3dcodebench/benchmark/categories/.
Run after cloning 3dcodebench: python3 src/fetch_tasks.py"""
import json, urllib.request
from pathlib import Path

BASE = "https://huggingface.co/datasets/YipengGao/3DCode/resolve/main/3DCodeBench"
ROOT = Path(__file__).resolve().parent.parent
if not (ROOT / "3dcodebench" / "core").is_dir():
    raise SystemExit("3dcodebench/ not found: clone it first (see README.md)")
s = json.loads((ROOT / "data" / "splits.json").read_text())
for c in s["dev"] + s["test"] + ["GlowingRocks_seed0"]:
    d = ROOT / "3dcodebench" / "benchmark" / "categories" / c
    d.mkdir(parents=True, exist_ok=True)
    for f in ("prompt_description.txt", "prompt_instruction.txt"):
        if not (d / f).exists():
            urllib.request.urlretrieve(f"{BASE}/{c}/{f}", d / (f + ".part"))
            (d / (f + ".part")).replace(d / f)
    print("ok", c)
