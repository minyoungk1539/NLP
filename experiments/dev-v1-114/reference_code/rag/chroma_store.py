"""로컬 Chroma 저장소. numpy 인덱스(index/<이름>/)와 같은 검색 결과를 내도록 맞춰 둔 것.

- 폴더: chroma_db/ (이 폴더 하나가 DB 전체). 컬렉션 이름 = 인덱스 이름 (예: ewha_fixed800)
- 거리: cosine. Chroma 기본값은 l2라서 컬렉션을 만들 때 꼭 지정한다.
  Chroma가 돌려주는 distance = 1 - cos 이므로 score = 1 - distance (numpy 인덱스의 score와 같은 값)
- 벡터: Upstage 임베딩을 직접 넣고 꺼낸다 (embedding_function=None → Chroma 기본 임베딩 모델을 쓰지 않음)
- 청크 정보(쪽 범위·메타)는 metadata의 chunk_json에 그대로 넣어, 꺼낼 때 원래 Chunk로 되살린다
- 사용 통계 전송(anonymized telemetry)은 끈다
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from . import config
from .corpus import Chunk
from .index import Hit, VectorIndex

CHROMA_DIR = config.ROOT / "chroma_db"
SPACE = "cosine"


def client(path: str | Path = CHROMA_DIR):
    import chromadb
    from chromadb.config import Settings

    return chromadb.PersistentClient(path=str(path), settings=Settings(anonymized_telemetry=False))


def create_from_index(index: VectorIndex, name: str, path: str | Path = CHROMA_DIR, overwrite: bool = False):
    """numpy 인덱스의 청크·벡터를 순서 그대로 Chroma 컬렉션에 넣는다 (새 임베딩 호출 없음)."""
    c = client(path)
    if name in [col.name for col in c.list_collections()]:
        if not overwrite:
            raise SystemExit(f"Chroma 컬렉션 '{name}'이 이미 있다 (다시 만들려면 --overwrite)")
        c.delete_collection(name)
    ids = [ch.chunk_id for ch in index.chunks]
    if len(set(ids)) != len(ids):
        raise SystemExit("chunk_id가 중복된다")
    if len(ids) != len(index.vectors):
        raise SystemExit(f"청크 {len(ids)}개와 벡터 {len(index.vectors)}개의 개수가 다르다")
    # 작은 컬렉션(학칙 75청크)은 기본 sync_threshold(1000)에 못 미쳐 HNSW 저장 기록(max_seq_id·index_metadata)이
    # 남지 않고, 열 때마다 HNSW 파일을 다시 쓴다 (2026-11-26 확인). 청크 수만큼으로 맞춰 한 번에 저장되게 한다.
    hnsw = {"space": SPACE}
    if len(ids) < 1000:
        hnsw.update(sync_threshold=len(ids), batch_size=len(ids))
    col = c.create_collection(name, configuration={"hnsw": hnsw}, embedding_function=None,
                              metadata={"source_index": f"index/{name}",
                                        "index_meta": json.dumps(index.meta, ensure_ascii=False)})
    step = c.get_max_batch_size()
    for s in range(0, len(ids), step):
        e = s + step
        col.add(ids=ids[s:e], embeddings=index.vectors[s:e].astype(np.float32),
                documents=[ch.text for ch in index.chunks[s:e]],
                metadatas=[{"order": i, "page_start": ch.page_start, "page_end": ch.page_end,
                            "chunk_json": json.dumps(ch.to_dict(), ensure_ascii=False)}
                           for i, ch in enumerate(index.chunks[s:e], start=s)])
    return col


class ChromaIndex:
    """VectorIndex.search와 같은 모양(list[Hit])으로 돌려주는 Chroma 검색기."""

    def __init__(self, name: str, path: str | Path = CHROMA_DIR):
        self.name = name
        self.col = client(path).get_collection(name, embedding_function=None)
        space = (self.col.configuration.get("hnsw") or {}).get("space")
        if space != SPACE:
            raise SystemExit(f"Chroma 컬렉션 '{name}'의 거리가 {space}다 ({SPACE}여야 numpy 검색과 같다)")
        self.meta = json.loads((self.col.metadata or {}).get("index_meta", "{}"))

    def count(self) -> int:
        return self.col.count()

    def search(self, qvec: np.ndarray, k: int) -> list[Hit]:
        r = self.col.query(query_embeddings=[np.asarray(qvec, dtype=np.float32)], n_results=k,
                           include=["metadatas", "distances"])
        return [Hit(Chunk(**json.loads(md["chunk_json"])), 1.0 - float(dist), rank)
                for rank, (md, dist) in enumerate(zip(r["metadatas"][0], r["distances"][0]), start=1)]


def get_all(col, include: list[str], page: int = 5000) -> dict:
    """컬렉션 전체를 page개씩 나눠 읽는다 (SQLite 변수 개수 한도 회피). 결과 모양은 col.get과 같다."""
    out = {"ids": [], **{k: [] for k in include}}
    off = 0
    while True:
        g = col.get(include=include, limit=page, offset=off)
        if not g["ids"]:
            break
        out["ids"] += list(g["ids"])
        for k in include:
            v = g.get(k)
            out[k] += list(v) if v is not None else []
        off += len(g["ids"])
    return out


class ExactChromaIndex:
    """Chroma 컬렉션을 저장소로 쓰고, 검색은 HNSW 근사 대신 전수(exact) cosine으로 한다 (Baseline v0, 2026-11-26~).

    - 시작할 때 컬렉션의 ID·벡터·본문·metadata를 모두 읽는다 (읽기 전용, Chroma 파일은 바꾸지 않음).
    - 점수 = cos(q, v) = (v·q) / (|v|·|q|). 저장 벡터는 바꾸지 않는다 (자체 정규화 없음).
    - 정렬: 점수 내림차순, 같은 점수면 저장 순서(ID 정렬) 기준 → 실행마다 같은 결과.
    """

    def __init__(self, name: str, path: str | Path = CHROMA_DIR):
        self.name = name
        self.col = client(path).get_collection(name, embedding_function=None)
        got = get_all(self.col, ["documents", "metadatas", "embeddings"])
        order = sorted(range(len(got["ids"])), key=lambda i: got["ids"][i])
        self.ids = [got["ids"][i] for i in order]
        self.docs = [got["documents"][i] for i in order]
        self.metas = [got["metadatas"][i] for i in order]
        self.vecs = np.asarray([got["embeddings"][i] for i in order], dtype=np.float32)
        self.norms = np.linalg.norm(self.vecs, axis=1)
        self.meta = json.loads((self.col.metadata or {}).get("index_meta", "{}"))

    def count(self) -> int:
        return len(self.ids)

    def top_k(self, qvec: np.ndarray, k: int) -> list[tuple[int, float]]:
        q = np.asarray(qvec, dtype=np.float32)
        denom = self.norms * float(np.linalg.norm(q))
        denom[denom == 0] = 1.0
        scores = (self.vecs @ q) / denom
        idx = np.argsort(-scores, kind="stable")[:k]
        return [(int(i), float(scores[i])) for i in idx]

    def search(self, qvec: np.ndarray, k: int) -> list[Hit]:
        """학칙 컬렉션용 (metadata의 chunk_json으로 Chunk 복원) — VectorIndex.search와 같은 모양."""
        return [Hit(Chunk(**json.loads(self.metas[i]["chunk_json"])), s, r)
                for r, (i, s) in enumerate(self.top_k(qvec, k), start=1)]

    def search_passages(self, qvec: np.ndarray, k: int) -> list[dict]:
        """외부 Corpus 컬렉션용 — 문서 제목·본문·점수."""
        return [{"id": self.ids[i], "title": (self.metas[i] or {}).get("title", ""), "text": self.docs[i],
                 "score": round(s, 4)} for i, s in self.top_k(qvec, k)]
