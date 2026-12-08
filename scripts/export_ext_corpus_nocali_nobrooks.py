"""Export team external_corpus (chroma) to numpy cache, excluding CALI (Pressbooks API) and Brooks (Google Docs export) sources. Same format as scripts/export_ext_corpus.py."""
import json, sys
from pathlib import Path
import numpy as np, chromadb
from chromadb.config import Settings
src, dst = Path(sys.argv[1]), Path(sys.argv[2])
EXCLUDE = {"cali-said-torts-2d", "cali-ristroph-criminal-law-2d", "cali-verkerke-contracts-1", "brooks-western-civ-v1", "brooks-western-civ-v2", "brooks-western-civ-v3"}
c = chromadb.PersistentClient(path=str(src), settings=Settings(anonymized_telemetry=False))
col = c.get_collection("external_corpus", embedding_function=None)
ids, docs, metas, vecs = [], [], [], []
off = 0
while True:
    g = col.get(include=["documents", "metadatas", "embeddings"], limit=5000, offset=off)
    if not g["ids"]: break
    ids += g["ids"]; docs += g["documents"]; metas += g["metadatas"]; vecs += list(g["embeddings"]); off += len(g["ids"])
total = len(ids)
order = sorted((i for i in range(total) if (metas[i] or {}).get("source_id") not in EXCLUDE), key=lambda i: ids[i])
V = np.asarray([vecs[i] for i in order], dtype=np.float32)
np.save(dst / "vectors.npy", V)
with open(dst / "chunks.jsonl", "w", encoding="utf-8") as f:
    for i in order:
        f.write(json.dumps({"id": ids[i], "title": (metas[i] or {}).get("title", ""), "text": docs[i]}, ensure_ascii=False) + "\n")
left = {(metas[i] or {}).get("source_id") for i in order}
print("total", total, "kept", len(order), "removed", total - len(order), "V", V.shape, "cali_left", len(left & EXCLUDE))
