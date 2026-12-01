"""holdout/dev 실행들을 라벨별로 묶어 분야별 정확도·호출 수·강제 답변 수를 집계한다.
사용: python ys/analyze.py data/dev/dev_mmlu_holdout.csv label=run_dir[,run_dir] ...  > json"""
import csv, json, sys
from collections import defaultdict
from pathlib import Path

qcsv = sys.argv[1]
subj = {r["question_id"]: r["subject"] for r in csv.DictReader(open(qcsv, encoding="utf-8"))}
out = {}
for arg in sys.argv[2:]:
    label, dirs = arg.split("=", 1)
    runs = []
    for d in dirs.split(","):
        rows = [json.loads(l) for l in open(Path(d) / "results.jsonl", encoding="utf-8")]
        rows = [r for r in rows if r["question_id"] in subj]
        runs.append({r["question_id"]: r for r in rows})
    agg = {"n_runs": len(runs), "runs": [], "by_subject": defaultdict(list)}
    for rs in runs:
        n = len(rs); c = sum(r["correct"] for r in rs.values())
        forced = sum(int((r.get("info") or {}).get("forced") or 0) for r in rs.values())
        agg["runs"].append({"n": n, "acc": round(100 * c / n, 2), "avg_calls": round(sum(r["calls"] for r in rs.values()) / n, 2),
                            "max_calls": max(r["calls"] for r in rs.values()), "fallback": sum(r["fallback"] for r in rs.values()),
                            "forced": forced, "avg_latency": round(sum(r["latency_s"] or 0 for r in rs.values()) / n, 1)})
        bys = defaultdict(lambda: [0, 0])
        for q, r in rs.items():
            bys[subj[q]][0] += r["correct"]; bys[subj[q]][1] += 1
        for s, (c_, n_) in bys.items():
            agg["by_subject"][s].append(round(100 * c_ / n_, 2))
    agg["mean_acc"] = round(sum(r["acc"] for r in agg["runs"]) / len(runs), 2)
    agg["by_subject"] = {s: round(sum(v) / len(v), 2) for s, v in agg["by_subject"].items()}
    # 문항별 정답 횟수 (교차 비교용)
    agg["per_q"] = {q: sum(rs[q]["correct"] for rs in runs if q in rs) / len(runs) for q in subj if all(q in rs for rs in runs)}
    out[label] = agg
json.dump(out, sys.stdout, ensure_ascii=False, indent=1)
