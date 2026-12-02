"""650문항(big+holdout) 전체 실행 변형 vs 기준 2회 실행: python ys/r2/cmp650.py <base pipe> <variant pipe> [variant tag]"""
import glob
import json
import random
import sys


def load(pipe, tag):
    ds = sorted(glob.glob(f"runs/*_{pipe}_{tag}"))
    return {r["question_id"]: r for r in map(json.loads, open(ds[-1] + "/results.jsonl", encoding="utf-8"))} if ds else {}


bp, vp = sys.argv[1:3]
vt = sys.argv[3] if len(sys.argv) > 3 else "p650_r1"
V = load(vp, vt)
pairs = []
for k in (1, 2):
    B = {**load(bp, f"big_r{k}"), **load(bp, f"hold_r{k}")}
    ids = [q for q in V if q in B]
    b = sum(B[q]["correct"] for q in ids); v = sum(V[q]["correct"] for q in ids)
    print(f"base r{k}: n={len(ids)} base {100*b/len(ids):.2f} var {100*v/len(ids):.2f} diff {100*(v-b)/len(ids):+.2f}")
    pairs += [(int(B[q]["correct"]), int(V[q]["correct"])) for q in ids]
n = len(pairs); d = [v - b for b, v in pairs]; rng = random.Random(0)
bs = sorted(sum(d[rng.randrange(n)] for _ in range(n)) / n * 100 for _ in range(2000))
calls = sum(r["calls"] for r in V.values()) / max(1, len(V))
fb = sum(r["fallback"] for r in V.values())
print(f"POOLED diff {100*sum(d)/n:+.2f} CI[{bs[50]:+.2f},{bs[1949]:+.2f}] W{sum(x>0 for x in d)}/L{sum(x<0 for x in d)} | var calls {calls:.2f} fallback {fb}")
