"""Download the geometry-only reference GLBs (<Cat>_000_geo.glb) for categories in splits.json.
Verified: benchmark <Cat>_seed0.py is byte-identical to 3DCodeData <Cat>_000_geo.py (checked Fork, Bowl)."""
import json, os, urllib.request
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
ROOT = Path(__file__).resolve().parent.parent
d = json.load(open(ROOT / "data" / "splits.json")); cats = [c.replace("_seed0", "") for c in d["dev"] + d["test"]]
B = "https://huggingface.co/datasets/YipengGao/3DCode/resolve/main/3DCodeData/"
os.makedirs(ROOT / "reference", exist_ok=True)
def get(c):
    dst = str(ROOT / "reference" / f"{c}_seed0.glb")
    if os.path.exists(dst) and os.path.getsize(dst) > 0: return None
    try: urllib.request.urlretrieve(f"{B}{c}_000/{c}_000_geo.glb", dst + ".part"); os.replace(dst + ".part", dst)
    except Exception as e: return (c, str(e))
with ThreadPoolExecutor(4) as ex: errs = [r for r in ex.map(get, cats) if r]
print("done", len(cats), "errors", errs)
