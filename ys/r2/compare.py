"""변형 vs 기준 비교 (같은 source 실행끼리 짝지어 비교, 문항×실행 단위 paired bootstrap).

python ys/r2/compare.py <base pipeline> <base tag pattern> <variant pipeline> <variant tag pattern> <src1,src2,...>
  예) ys_noctx_sc {s} ys_sc_judge rp_{s} hold_r1,hold_r2,big_r1,big_r2
"""
import glob
import json
import random
import sys


def load(pipe, tag):
    ds = sorted(glob.glob(f"runs/*_{pipe}_{tag}"))
    if not ds:
        return None
    out = {}
    for l in open(ds[-1] + "/results.jsonl", encoding="utf-8"):
        r = json.loads(l)
        out[r["question_id"]] = r
    return out


def main():
    bp, bt, vp, vt, srcs = sys.argv[1:6]
    pairs, rows = [], []
    for s in srcs.split(","):
        b, v = load(bp, bt.format(s=s)), load(vp, vt.format(s=s))
        if not b or not v:
            print(f"{s}: missing"); continue
        ids = [q for q in b if q in v]
        bc = sum(b[q]["correct"] for q in ids); vc = sum(v[q]["correct"] for q in ids)
        w = sum(v[q]["correct"] and not b[q]["correct"] for q in ids)
        lo = sum(b[q]["correct"] and not v[q]["correct"] for q in ids)
        dis = [q for q in ids if len((v[q].get("info") or {}).get("votes") or []) == 3]
        calls = sum(v[q]["calls"] for q in ids) / len(ids)
        rows.append((s, len(ids), 100 * bc / len(ids), 100 * vc / len(ids), w, lo, len(dis),
                     100 * sum(b[q]["correct"] for q in dis) / max(1, len(dis)),
                     100 * sum(v[q]["correct"] for q in dis) / max(1, len(dis)), calls))
        pairs += [(int(b[q]["correct"]), int(v[q]["correct"])) for q in ids]
    print(f"{'src':8} {'n':>4} {'base':>6} {'var':>6} {'W':>3} {'L':>3} {'n3':>4} {'base3':>6} {'var3':>6} {'calls':>5}")
    for r in rows:
        print(f"{r[0]:8} {r[1]:4d} {r[2]:6.1f} {r[3]:6.1f} {r[4]:3d} {r[5]:3d} {r[6]:4d} {r[7]:6.1f} {r[8]:6.1f} {r[9]:5.2f}")
    if pairs:
        n = len(pairs)
        d = [v - b for b, v in pairs]
        rng = random.Random(0)
        bs = sorted(sum(d[rng.randrange(n)] for _ in range(n)) / n * 100 for _ in range(2000))
        W = sum(x > 0 for x in d); L = sum(x < 0 for x in d)
        print(f"POOLED n={n} base {100*sum(b for b,_ in pairs)/n:.2f} var {100*sum(v for _,v in pairs)/n:.2f} "
              f"diff {100*sum(d)/n:+.2f} CI[{bs[50]:+.2f},{bs[1949]:+.2f}] W{W}/L{L}")


main()
