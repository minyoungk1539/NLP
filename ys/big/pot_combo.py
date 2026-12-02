"""PoT 결과를 실행 결과에 덮어쓴 정확도. python ys/big/pot_combo.py pot.json run[,run...]"""
import json, sys
P = json.load(open(sys.argv[1], encoding="utf-8"))
for d in sys.argv[2].split(","):
    R = {}
    for l in open(f"runs/{d}/results.jsonl", encoding="utf-8"):
        r = json.loads(l); R[r["question_id"]] = r
    Q = [q for q in P if q in R]
    base = sum(R[q]["correct"] for q in Q)
    comb = sum((P[q]["letter"] == P[q]["gold"]) if P[q]["letter"] else R[q]["correct"] for q in Q)
    fixed = [q for q in Q if P[q]["letter"] == P[q]["gold"] and not R[q]["correct"]]
    broke = [q for q in Q if P[q]["letter"] and P[q]["letter"] != P[q]["gold"] and R[q]["correct"]]
    print(f"{d[-24:]}: numeric {len(Q)} base {base} -> +PoT {comb}  (fixed {len(fixed)}, broke {len(broke)}); total run acc {100*sum(r['correct'] for r in R.values())/len(R):.1f} -> {100*(sum(r['correct'] for r in R.values())-base+comb)/len(R):.1f}")
