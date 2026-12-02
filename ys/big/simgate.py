"""검색 유사도(생성 질의 ↔ Top 청크 cosine)별로 ctx vs noctx 정확도 비교 → 유사도 게이팅 가능성.
python ys/big/simgate.py ctx_run[,ctx_run2] noctx_run[,noctx_run2]"""
import json, sys, collections
import numpy as np
sys.path.insert(0, ".")
import openai.resources.embeddings  # noqa
from rag.embeddings import make_embedder
def load(ds):
    out = collections.defaultdict(list)
    for d in ds.split(","):
        for l in open(f"runs/{d}/results.jsonl", encoding="utf-8"):
            r = json.loads(l); out[r["question_id"]].append(r)
    return out
A, B = load(sys.argv[1]), load(sys.argv[2])
Q = sorted(set(A) & set(B))
V = np.load("index/ext_v1/vectors.npy"); V = V / np.linalg.norm(V, axis=1, keepdims=True)
ids = [json.loads(l)["id"] for l in open("index/ext_v1/chunks.jsonl", encoding="utf-8")]
pos = {c: i for i, c in enumerate(ids)}
qtext = [A[q][0]["info"].get("query") or A[q][0]["question"] for q in Q]
emb = make_embedder(False)
E = []
for i in range(0, len(qtext), 50):
    E.append(emb.embed_queries(qtext[i:i + 50]))
E = np.vstack(E); E = E / np.linalg.norm(E, axis=1, keepdims=True)
s1, s5 = {}, {}
for j, q in enumerate(Q):
    rid = [pos[c] for c in A[q][0]["info"].get("ext_retrieved", []) if c in pos]
    sims = V[rid] @ E[j]
    s1[q], s5[q] = float(sims.max()), float(sims.mean())
acc = lambda R, S: 100 * np.mean([np.mean([r["correct"] for r in R[q]]) for q in S])
for name, s in (("top1", s1), ("mean5", s5)):
    qs = sorted(Q, key=lambda q: s[q])
    print(f"\n## {name} 유사도 5분위")
    for k in range(5):
        S = qs[k * len(qs) // 5:(k + 1) * len(qs) // 5]
        print(f"q{k+1} [{s[S[0]]:.3f}-{s[S[-1]]:.3f}] n={len(S)}  ctx {acc(A, S):5.1f}  noctx {acc(B, S):5.1f}  diff {acc(A, S)-acc(B, S):+5.1f}")
json.dump({q: [s1[q], s5[q]] for q in Q}, open("ys/big/sims_" + sys.argv[1].split(",")[0][-12:] + ".json", "w"))
