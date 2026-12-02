"""큰 표본 오류 분석: python ys/big/analyze_big.py data/dev/dev_mmlu_big.csv label=run[,run] ...
첫 라벨이 기준. 분야·출처·문항 특성별 정확도, 잘림, 쌍별 승패, 오프라인 다수결, 답 위치 분포."""
import json, sys, re, collections, itertools
import pandas as pd
sys.path.insert(0, ".")
from rag.parser import load_questions

csv = sys.argv[1]
df = pd.read_csv(csv)
meta = {}
qs = {q.qid: q for q in load_questions(csv)}
for _, r in df.iterrows():
    q = qs[r.question_id]
    src = re.search(r"\(([^)]+)\)\s*$", r.source).group(1)
    stem = q.stem
    opts = list(q.options.values())
    numeric = sum(bool(re.fullmatch(r"[\s$€£%\-+.,\d/a-zA-Z]{0,4}[\d][\d\s$€£%\-+.,/]*[a-zA-Z%]{0,12}", o.strip())) for o in opts) >= len(opts) * 0.6
    meta[r.question_id] = dict(subject=r.subject, src=("stemez" if "stemez" in src else "ori_mmlu" if "ori_mmlu" in src else src.split("-")[0]),
                               passage=bool(re.search(r"refers to the following|following (passage|excerpt|quote)", stem, re.I)),
                               numeric=numeric, nopt=len(opts), long=len(stem) > 900, gold=q.gold)

runs = {}
for arg in sys.argv[2:]:
    lab, dirs = arg.split("=", 1)
    per = collections.defaultdict(list)
    for d in dirs.split(","):
        for l in open(f"runs/{d}/results.jsonl", encoding="utf-8"):
            r = json.loads(l)
            if r["question_id"] in meta:
                per[r["question_id"]].append(r)
    runs[lab] = per
labs = list(runs)
common = set(meta)
for lab in labs:
    common &= set(runs[lab])
print(f"문항 {len(common)}개 (모든 라벨 공통)")
acc = lambda lab, S: 100 * sum(sum(r["correct"] for r in runs[lab][q]) / len(runs[lab][q]) for q in S) / max(1, len(S))
forced = lambda lab, S: 100 * sum(sum(int((r.get("info") or {}).get("forced") or 0) > 0 for r in runs[lab][q]) / len(runs[lab][q]) for q in S) / max(1, len(S))

def table(title, groups):
    print(f"\n## {title}")
    print(f"{'group':22s} {'n':>4} " + " ".join(f"{l[:12]:>12s}" for l in labs))
    for g, S in groups:
        S = [q for q in S if q in common]
        if S:
            print(f"{g:22s} {len(S):>4} " + " ".join(f"{acc(l, S):12.1f}" for l in labs))

C = sorted(common)
table("전체", [("all", C)])
table("분야", [(s, [q for q in C if meta[q]["subject"] == s]) for s in ["law", "psychology", "business", "philosophy", "history"]])
table("출처", [(s, [q for q in C if meta[q]["src"] == s]) for s in sorted({m["src"] for m in meta.values()})])
table("특성", [("passage-based", [q for q in C if meta[q]["passage"]]), ("numeric options", [q for q in C if meta[q]["numeric"]]),
               ("stem>900자", [q for q in C if meta[q]["long"]]), ("options<10", [q for q in C if meta[q]["nopt"] < 10])])
print("\n## 강제 답변(잘림) 비율")
for l in labs:
    print(f"{l:14s} " + " ".join(f"{s[:4]} {forced(l, [q for q in C if meta[q]['subject'] == s]):5.1f}" for s in ["law", "psychology", "business", "philosophy", "history"]) + f"  all {forced(l, C):5.1f}")

def right(lab, q):  # 문항별 다수(실행이 여러 개면 첫 실행)
    return runs[lab][q][0]["correct"]
def pred(lab, q):
    return runs[lab][q][0]["pred"]
print("\n## 쌍별 승/패 (행이 열보다 더 맞힌 수 / 더 틀린 수), 첫 실행 기준")
for a, b in itertools.combinations(labs, 2):
    w = [q for q in C if right(a, q) and not right(b, q)]; lo = [q for q in C if right(b, q) and not right(a, q)]
    bys = collections.Counter(meta[q]["subject"][:4] for q in w); byl = collections.Counter(meta[q]["subject"][:4] for q in lo)
    print(f"{a} vs {b}: +{len(w)} / -{len(lo)}   " + " ".join(f"{s}:+{bys[s]}/-{byl[s]}" for s in ["law", "psyc", "busi", "phil", "hist"]))
if len(labs) >= 3:
    print("\n## 오프라인 다수결 (첫 실행)")
    for combo in itertools.combinations(labs, 3):
        ok = 0
        for q in C:
            ps = [pred(l, q) for l in combo]
            c = collections.Counter(p for p in ps if p)
            best = max(c.items(), key=lambda kv: (kv[1], -ps.index(kv[0])))[0] if c else None
            ok += best == meta[q]["gold"]
        print(f"{'+'.join(combo)}: {100 * ok / len(C):.1f}")
    print("oracle(any right):", f"{100 * sum(any(right(l, q) for l in labs) for q in C) / len(C):.1f}",
          " all wrong:", sum(not any(right(l, q) for l in labs) for q in C))
print("\n## 답 위치 분포 (gold vs 예측, 10지선다만)")
ten = [q for q in C if meta[q]["nopt"] == 10]
g = collections.Counter(meta[q]["gold"] for q in ten)
print("gold  " + " ".join(f"{k}:{g[k]:3d}" for k in "ABCDEFGHIJ"))
for l in labs:
    p = collections.Counter(pred(l, q) for q in ten)
    print(f"{l[:5]:5s} " + " ".join(f"{k}:{p[k]:3d}" for k in "ABCDEFGHIJ"))
