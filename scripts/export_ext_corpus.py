"""oesnooy Chroma v1의 external_corpus를 numpy 캐시(index/ext_v1)로 내보낸다 (새 임베딩 호출 없음)."""
import json, sys
from pathlib import Path
import numpy as np, chromadb
from chromadb.config import Settings
src, dst = Path(sys.argv[1]), Path(sys.argv[2])
c = chromadb.PersistentClient(path=str(src), settings=Settings(anonymized_telemetry=False))
print([x.name for x in c.list_collections()])
col = c.get_collection("external_corpus", embedding_function=None)
ids, docs, metas, vecs = [], [], [], []
off = 0
while True:
    g = col.get(include=["documents", "metadatas", "embeddings"], limit=5000, offset=off)
    if not g["ids"]: break
    ids += g["ids"]; docs += g["documents"]; metas += g["metadatas"]; vecs += list(g["embeddings"]); off += len(g["ids"])
order = sorted(range(len(ids)), key=lambda i: ids[i])
V = np.asarray([vecs[i] for i in order], dtype=np.float32)
np.save(dst / "vectors.npy", V)
with open(dst / "chunks.jsonl", "w", encoding="utf-8") as f:
    for i in order:
        f.write(json.dumps({"id": ids[i], "title": (metas[i] or {}).get("title", ""), "text": docs[i]}, ensure_ascii=False) + "\n")
print(V.shape, json.dumps(metas[order[0]], ensure_ascii=False)[:300])
