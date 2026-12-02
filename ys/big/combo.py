"""두 실행(ctx, noctx)을 문항별로 합치는 규칙들의 오프라인 정확도. python ys/big/combo.py ctx_run noctx_run [extra_run]"""
import json, sys, collections
def load(d):
    R = {}
    for l in open(f"runs/{d}/results.jsonl", encoding="utf-8"):
        r = json.loads(l); R[r["question_id"]] = r
    return R
A, B = load(sys.argv[1]), load(sys.argv[2])
C = load(sys.argv[3]) if len(sys.argv) > 3 else None
Q = sorted(set(A) & set(B) & (set(C) if C else set(A)))
f = lambda r: int((r.get("info") or {}).get("forced") or 0) > 0
gold = {q: A[q]["gold"] for q in Q}
def acc(pick):
    return 100 * sum(pick(q) == gold[q] for q in Q) / len(Q)
rules = {
    "ctx": lambda q: A[q]["pred"],
    "noctx": lambda q: B[q]["pred"],
    "disagree->noctx_unless_noctx_forced": lambda q: A[q]["pred"] if (A[q]["pred"] != B[q]["pred"] and f(B[q]) and not f(A[q])) else B[q]["pred"],
    "disagree->ctx_unless_ctx_forced": lambda q: B[q]["pred"] if (A[q]["pred"] != B[q]["pred"] and f(A[q]) and not f(B[q])) else A[q]["pred"],
    "subject: hist->noctx else ctx": lambda q: B[q]["pred"] if q[2:5] == "HIS" else A[q]["pred"],
}
if C:
    def maj(q):
        ps = [A[q]["pred"], B[q]["pred"], C[q]["pred"]]
        c = collections.Counter(p for p in ps if p)
        return max(c.items(), key=lambda kv: (kv[1], -ps.index(kv[0])))[0] if c else None
    rules["majority(ctx,noctx,3rd)"] = maj
    def maj_n(q):
        ps = [B[q]["pred"], A[q]["pred"], C[q]["pred"]]
        c = collections.Counter(p for p in ps if p)
        return max(c.items(), key=lambda kv: (kv[1], -ps.index(kv[0])))[0] if c else None
    rules["majority tie->noctx"] = maj_n
for k, fn in rules.items():
    print(f"{k:40s} {acc(fn):.1f}")
dis = [q for q in Q if A[q]["pred"] != B[q]["pred"]]
print(f"\n불일치 {len(dis)}/{len(Q)}: ctx맞음 {sum(A[q]['correct'] for q in dis)}, noctx맞음 {sum(B[q]['correct'] for q in dis)}, 둘다틀림 {sum(not A[q]['correct'] and not B[q]['correct'] for q in dis)}")
for fa in (0, 1):
    for fb in (0, 1):
        S = [q for q in dis if f(A[q]) == fa and f(B[q]) == fb]
        print(f"  ctx_forced={fa} noctx_forced={fb}: n={len(S)} ctx맞음 {sum(A[q]['correct'] for q in S)} noctx맞음 {sum(B[q]['correct'] for q in S)}")
agree = [q for q in Q if A[q]["pred"] == B[q]["pred"]]
print(f"일치 {len(agree)}: 정확도 {100*sum(A[q]['correct'] for q in agree)/len(agree):.1f}")
