"""강건성: 표본(big·holdout·big2)·과목별로 repro / noctx / noctx_sc 정확도와 차이."""
import glob
import json
import random
from collections import defaultdict

SETS = {"big": ["big_r1", "big_r2"], "hold": ["hold_r1", "hold_r2"], "big2": ["big2_r1"]}
PIPES = ["ys_repro", "ys_noctx", "ys_noctx_sc"]


def load(pipe, tag):
    ds = sorted(glob.glob(f"runs/*_{pipe}_{tag}"))
    if not ds:
        return {}
    return {r["question_id"]: r for r in map(json.loads, open(ds[-1] + "/results.jsonl", encoding="utf-8"))}


acc = defaultdict(lambda: [0, 0])          # (set, subject, pipe) -> [correct, n]
paired = defaultdict(list)                 # (set, pipeA, pipeB) -> [(a,b)]
for s, tags in SETS.items():
    for t in tags:
        R = {p: load(p, t) for p in PIPES}
        for p, rr in R.items():
            for q, r in rr.items():
                subj = q.split("-")[1]
                for key in ((s, subj, p), (s, "ALL", p), ("ALL", subj, p), ("ALL", "ALL", p)):
                    acc[key][0] += r["correct"]; acc[key][1] += 1
        for a, b in (("ys_repro", "ys_noctx"), ("ys_noctx", "ys_noctx_sc"), ("ys_repro", "ys_noctx_sc")):
            ids = [q for q in R[a] if q in R[b]]
            for q in ids:
                for k in ((s, a, b), ("ALL", a, b)):
                    paired[k].append((int(R[a][q]["correct"]), int(R[b][q]["correct"])))


def ci(pairs):
    n = len(pairs); d = [b - a for a, b in pairs]; rng = random.Random(0)
    bs = sorted(sum(d[rng.randrange(n)] for _ in range(n)) / n * 100 for _ in range(2000))
    return 100 * sum(d) / n, bs[50], bs[1949], sum(x > 0 for x in d), sum(x < 0 for x in d), n


print("== 정확도 (%) [문항×실행 수]")
subs = ["LAW", "PSY", "BUS", "PHI", "HIS", "ALL"]
for s in list(SETS) + ["ALL"]:
    for p in PIPES:
        cells = []
        for sub in subs:
            c, n = acc[(s, sub, p)]
            cells.append(f"{100 * c / n:5.1f}" if n else "   - ")
        print(f"{s:5} {p:12} " + " ".join(cells) + f"  [n={acc[(s, 'ALL', p)][1]}]")
print("      " + " " * 12 + " ".join(f"{x:>5}" for x in subs))
print("\n== paired 차이 (B-A, %p) 95% bootstrap CI")
for k, v in sorted(paired.items()):
    if v:
        d, lo, hi, w, l, n = ci(v)
        print(f"{k[0]:5} {k[1]:>12} -> {k[2]:12} {d:+5.2f} [{lo:+.2f},{hi:+.2f}] W{w}/L{l} n={n}")
