"""선택지 순서 투표(ys_sc_perm[_fx]) vs 적응형 다수결(ys_noctx_sc[_fx]): 표본별 + 전체 (문항 단위 클러스터 bootstrap)."""
import glob
import json
import random
from collections import defaultdict


def load(pipe, tag):
    ds = sorted(glob.glob(f"runs/*_{pipe}_{tag}"))
    return {r["question_id"]: int(r["correct"]) for r in map(json.loads, open(ds[-1] + "/results.jsonl", encoding="utf-8"))} if ds else {}


def merge(*ds):
    out = {}
    for d in ds:
        out.update(d)
    return out


sets = {
    "650": ([load("ys_sc_perm", "p650_r1")],
            [merge(load("ys_noctx_sc", "big_r1"), load("ys_noctx_sc", "hold_r1")),
             merge(load("ys_noctx_sc", "big_r2"), load("ys_noctx_sc", "hold_r2"))]),
    "big2": ([load("ys_sc_perm_fx", "big2_r1"), load("ys_sc_perm_fx", "big2_r2")], [load("ys_noctx_sc_fx", "rp_big2_r1")]),
    "lock": ([load("ys_sc_perm_fx", "lock_r1"), load("ys_sc_perm_fx", "lock_r2")],
             [load("ys_noctx_sc_fx", "lock_r1"), load("ys_noctx_sc_fx", "lock_r2")]),
}
allq = {}
for name, (V, B) in sets.items():
    V = [v for v in V if v]; B = [b for b in B if b]
    ids = [q for q in V[0] if all(q in v for v in V) and all(q in b for b in B)]
    per = {q: (sum(v[q] for v in V) / len(V), sum(b[q] for b in B) / len(B)) for q in ids}
    allq.update({f"{name}:{q}": x for q, x in per.items()})
    va = 100 * sum(x[0] for x in per.values()) / len(per); ba = 100 * sum(x[1] for x in per.values()) / len(per)
    rng = random.Random(0); d = [x[0] - x[1] for x in per.values()]; n = len(d)
    bs = sorted(sum(d[rng.randrange(n)] for _ in range(n)) / n * 100 for _ in range(2000))
    print(f"{name:5} n={n} perm_runs={len(V)} sc_runs={len(B)} sc {ba:.2f} perm {va:.2f} diff {va - ba:+.2f} CI[{bs[50]:+.2f},{bs[1949]:+.2f}]")
d = [x[0] - x[1] for x in allq.values()]; n = len(d); rng = random.Random(0)
bs = sorted(sum(d[rng.randrange(n)] for _ in range(n)) / n * 100 for _ in range(2000))
print(f"ALL   n={n} diff {100 * sum(d) / n:+.2f} CI[{bs[50]:+.2f},{bs[1949]:+.2f}]")
