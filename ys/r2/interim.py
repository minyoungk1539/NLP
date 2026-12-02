"""진행 중 실행 로그(✓/✗)와 기준 실행 results를 같은 문항끼리 비교: interim.py <log> <base pipe> <base tag>"""
import glob, json, re, sys
log, bp, bt = sys.argv[1:4]
V = {m.group(1): m.group(2) == "✓" for m in re.finditer(r"\] (\S+) mmlu\s+pred=\S+ (✓|✗)", open(log, encoding="utf-8").read())}
d = sorted(glob.glob(f"runs/*_{bp}_{bt}"))[-1]
B = {r["question_id"]: r["correct"] for r in map(json.loads, open(d + "/results.jsonl", encoding="utf-8"))}
ids = [q for q in V if q in B]
print(f"{log.split('/')[-1]:40} n={len(ids)} base {100*sum(B[q] for q in ids)/len(ids):.1f} var {100*sum(V[q] for q in ids)/len(ids):.1f} "
      f"W{sum(V[q] and not B[q] for q in ids)}/L{sum(B[q] and not V[q] for q in ids)}")
