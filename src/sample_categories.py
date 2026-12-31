"""Randomly pick evaluation categories from the 212 3DCodeBench categories (the paper's own filtered pool).
Reproducible: same --seed and sizes give the same output. Writes splits.json (or --out).
  python3 src/sample_categories.py [--seed 42] [--dev 10] [--test 30] [--out splits.json]"""
import argparse, json, random
from pathlib import Path
DATA = Path(__file__).resolve().parent.parent / "data"
ap = argparse.ArgumentParser()
ap.add_argument("--seed", type=int, default=42)
ap.add_argument("--dev", type=int, default=10)
ap.add_argument("--test", type=int, default=30)
ap.add_argument("--out", default=str(DATA / "splits.json"))  # use another file for pilots so splits.json stays untouched
a = ap.parse_args()
cats = sorted(open(DATA / "all_categories.txt").read().split())
pick = random.Random(a.seed).sample(cats, a.dev + a.test)
json.dump({"seed": a.seed, "pool": len(cats), "dev": pick[:a.dev], "test": pick[a.dev:]},
          open(a.out, "w"), indent=1)
print(f"pool {len(cats)} -> dev {a.dev}, test {a.test}, seed {a.seed}")
