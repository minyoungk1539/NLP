"""윤서의 Chroma DB(chroma_db/)를 chromadb 없이 읽어 이 프로젝트의 VectorIndex 형식(index/<이름>/)으로 옮긴다.

    python scripts/chroma_to_index.py --collection external_corpus --out index/ext_v1
    python scripts/chroma_to_index.py --collection external_corpus --inspect     # 저장 없이 확인만

왜 chromadb로 열지 않나
  - chromadb 1.5.9(Windows)로 이 DB를 열면 get(embeddings)·query 둘 다 Rust HNSW 로딩에서 access violation으로 죽는다.
  - 또 열기만 해도 chroma.sqlite3가 바뀐다 (복사본으로 확인). 원본을 건드리지 않으려고 직접 읽는다.

읽는 방법 (모두 읽기 전용)
  - 본문·메타: chroma.sqlite3를 mode=ro로 열어 embeddings / embedding_metadata 표에서 읽는다
    (본문 = key 'chroma:document', 나머지 key는 metadata).
  - 벡터 ①: <vector segment>/data_level0.bin. header.bin의 값(요소 크기 4236, 데이터 위치 132, 라벨 위치 4228,
    요소 수)을 읽어 요소마다 float32×dim 벡터와 uint64 라벨을 꺼낸다.
    라벨 → 청크 ID는 index_metadata.pickle의 id_to_label. 이 pickle은 dict·str·int만 담고 있어
    클래스 import를 전부 막은 Unpickler로 읽는다 (코드 실행 불가).
  - 벡터 ②: HNSW 파일에 아직 반영되지 않은 추가분은 embeddings_queue(operation 0 = ADD, float32)에서 읽는다.
  - 둘을 합쳐 sqlite의 청크 ID 전부에 벡터가 하나씩 있는지 확인한다.
  - cosine 공간 HNSW는 벡터를 정규화해 저장한다. 원래 길이는 length.bin에 있고, 윤서 기록상 원본 길이도 1 ± 2.2e-7이라
    정규화된 벡터의 내적 = cosine으로 그대로 쓴다.

출력 (rag/index.py VectorIndex.load 형식): chunks.jsonl (Chunk: chunk_id, text, page_start=0, page_end=0,
  meta = Chroma metadata 그대로), vectors.npy (float32, 청크 ID 정렬 순), meta.json
"""
from __future__ import annotations

import argparse
import io
import json
import pickle
import sqlite3
import struct
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from rag.corpus import Chunk  # noqa: E402
from rag.index import VectorIndex  # noqa: E402

HEADER_FMT = "<iQQQQQQiIQQQdQ"   # version, offsetLevel0, max_elements, cur_count, size_per_elem, label_offset,
                                 # offsetData, maxlevel, enterpoint, maxM, maxM0, M, mult, ef_construction


class _NoGlobals(pickle.Unpickler):
    def find_class(self, module, name):            # 어떤 클래스·함수도 불러오지 않는다
        raise pickle.UnpicklingError(f"global not allowed: {module}.{name}")


def _ro(db: Path) -> sqlite3.Connection:
    return sqlite3.connect(f"file:{db.as_posix()}?mode=ro", uri=True)


def read_collection(chroma_dir: Path, name: str) -> dict:
    con = _ro(chroma_dir / "chroma.sqlite3")
    cur = con.cursor()
    cid, = cur.execute("select id from collections where name=?", (name,)).fetchone()
    segs = dict(cur.execute("select scope, id from segments where collection=?", (cid,)).fetchall())
    vec_seg, meta_seg = segs["VECTOR"], segs["METADATA"]
    cmeta = dict(cur.execute("select key, str_value from collection_metadata where collection_id=?", (cid,)).fetchall())

    # 본문·메타
    rows = cur.execute("select id, embedding_id from embeddings where segment_id=?", (meta_seg,)).fetchall()
    rowid_to_cid = dict(rows)
    docs, metas = {}, {c: {} for c in rowid_to_cid.values()}
    for rid, key, s, i, f, b in cur.execute(
            "select m.id, m.key, m.string_value, m.int_value, m.float_value, m.bool_value from embedding_metadata m "
            "join embeddings e on m.id=e.id where e.segment_id=?", (meta_seg,)):
        c = rowid_to_cid[rid]
        val = s if s is not None else (i if i is not None else (f if f is not None else (bool(b) if b is not None else None)))
        if key == "chroma:document":
            docs[c] = val
        else:
            metas[c][key] = val

    # 벡터 ①: HNSW data_level0.bin
    seg_dir = chroma_dir / vec_seg
    h = dict(zip("version offsetLevel0 max_elements cur_count size_per_elem label_offset offsetData maxlevel "
                 "enterpoint maxM maxM0 M mult ef_construction".split(),
                 struct.unpack(HEADER_FMT, (seg_dir / "header.bin").read_bytes()[:struct.calcsize(HEADER_FMT)])))
    with open(seg_dir / "index_metadata.pickle", "rb") as f:
        pm = _NoGlobals(io.BytesIO(f.read())).load()
    dim = (h["label_offset"] - h["offsetData"]) // 4            # pickle의 dimensionality는 None으로 저장돼 있다
    if pm.get("dimensionality") not in (None, dim):
        raise SystemExit(f"차원 불일치: header {dim}, pickle {pm['dimensionality']}")
    label_to_id = {int(v): k for k, v in pm["id_to_label"].items()}
    raw = np.fromfile(seg_dir / "data_level0.bin", dtype=np.uint8)
    n = h["cur_count"]
    if raw.size < n * h["size_per_elem"]:
        raise SystemExit(f"data_level0.bin이 짧다: {raw.size} < {n}×{h['size_per_elem']}")
    el = raw[: n * h["size_per_elem"]].reshape(n, h["size_per_elem"])
    vecs = el[:, h["offsetData"]: h["offsetData"] + 4 * dim].copy().view(np.float32)
    labels = el[:, h["label_offset"]: h["label_offset"] + 8].copy().view(np.uint64).ravel()
    vec_by_id = {label_to_id[int(l)]: vecs[k] for k, l in enumerate(labels) if int(l) in label_to_id}

    # 벡터 ②: 아직 HNSW에 안 들어간 queue (ADD = operation 0, float32 = encoding 'FLOAT32')
    topic = f"persistent://default/default/{cid}"
    queued = 0
    for c, op, enc, blob in cur.execute(
            "select id, operation, encoding, vector from embeddings_queue where topic=? order by seq_id", (topic,)):
        if op != 0:
            raise SystemExit(f"queue에 ADD가 아닌 작업이 있다 (operation={op}, id={c}) — 처리 규칙이 필요")
        if enc and enc.upper() != "FLOAT32":
            raise SystemExit(f"queue 벡터 인코딩이 {enc}")
        if c not in vec_by_id:
            queued += 1
        vec_by_id[c] = np.frombuffer(blob, dtype=np.float32)
    con.close()

    ids = sorted(rowid_to_cid.values())
    missing = [c for c in ids if c not in vec_by_id]
    extra = [c for c in vec_by_id if c not in metas]
    return {"name": name, "collection_id": cid, "collection_meta": cmeta, "header": h, "dim": dim,
            "hnsw_elements": int(n), "queued_added": queued, "ids": ids, "docs": docs, "metas": metas,
            "vectors": np.stack([vec_by_id[c] for c in ids]) if not missing else None,
            "missing_vectors": missing, "vectors_without_text": extra,
            "missing_text": [c for c in ids if docs.get(c) is None]}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--chroma", default=str(ROOT / "chroma_db"))
    ap.add_argument("--collection", default="external_corpus")
    ap.add_argument("--out", default=None)
    ap.add_argument("--inspect", action="store_true")
    a = ap.parse_args()
    t0 = time.time()
    c = read_collection(Path(a.chroma), a.collection)
    norms = np.linalg.norm(c["vectors"], axis=1) if c["vectors"] is not None else None
    print(json.dumps({"collection": c["name"], "chunks": len(c["ids"]), "dim": c["dim"], "hnsw_elements": c["hnsw_elements"],
                      "queued_added": c["queued_added"], "missing_vectors": len(c["missing_vectors"]),
                      "vectors_without_text": len(c["vectors_without_text"]), "missing_text": len(c["missing_text"]),
                      "norm_min": None if norms is None else float(norms.min()),
                      "norm_max": None if norms is None else float(norms.max()),
                      "meta_keys": sorted({k for m in c["metas"].values() for k in m}),
                      "collection_meta_keys": sorted(c["collection_meta"]), "read_s": round(time.time() - t0, 1)},
                     ensure_ascii=False))
    if a.inspect or not a.out:
        return 0
    if c["missing_vectors"] or c["missing_text"]:
        raise SystemExit("벡터나 본문이 빠진 청크가 있어 저장하지 않는다")
    chunks = [Chunk(cid, c["docs"][cid], 0, 0, dict(c["metas"][cid])) for cid in c["ids"]]
    meta = {"name": Path(a.out).name, "source": f"chroma_db/{c['name']} (윤서 Corpus v1)",
            "chroma_collection_id": c["collection_id"],
            "chroma_index_meta": c["collection_meta"].get("index_meta"),
            "embedder": "solar-embedding-2 (passage)", "n_chunks": len(chunks), "dim": c["dim"],
            "vectors": "HNSW data_level0(cosine 공간, 정규화 저장) + embeddings_queue", "converted_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            "converter": "scripts/chroma_to_index.py"}
    out = Path(a.out)
    if out.exists():
        raise SystemExit(f"{out}가 이미 있다")
    VectorIndex(chunks, c["vectors"].astype(np.float32), meta).save(out)
    print(f"saved {out} ({len(chunks)} chunks)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
