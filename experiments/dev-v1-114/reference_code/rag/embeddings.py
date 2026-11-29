"""임베딩 래퍼. 문서용(passage)과 질문용(query) 모델이 다르다는 점에 주의.

- 문서: solar-embedding-2-passage / 질문: solar-embedding-2-query (config.EMBED_*_MODEL)
- Baseline v0: 자체 L2 정규화를 하지 않는다. Upstage가 돌려준 벡터를 그대로 쓴다.
  유사도는 cosine으로 계산한다 (Chroma 컬렉션의 cosine 공간, numpy 인덱스는 index.VectorIndex.search).
  참고: 2026-11-26 확인 결과 Upstage 원본 passage 벡터 23,269개의 길이는 1 ± 2.2e-7이어서,
  이전에 정규화해 저장한 벡터와 원본 벡터의 차이는 float32 반올림 수준이다 (재임베딩 불필요).
- 임베딩 호출은 LLM 호출 5회 제한에 포함되지 않는다.
"""
from __future__ import annotations

import threading
import zlib

import numpy as np

from . import config


class UpstageEmbedder:
    model_id = "solar-embedding-2"

    def __init__(self, api_key: str | None = None, batch_size: int = 32, max_retries: int = 0):
        from openai import OpenAI

        self.client = OpenAI(api_key=api_key or config.get_api_key(), base_url=config.BASE_URL,
                             timeout=120, max_retries=max_retries)   # Baseline v0: SDK 자동 재시도 끔
        self.batch_size = batch_size
        self._cache: dict[str, np.ndarray] = {}
        self._lock = threading.Lock()

    def _embed(self, texts: list[str], model: str) -> np.ndarray:
        out = []
        for i in range(0, len(texts), self.batch_size):
            batch = texts[i:i + self.batch_size]
            resp = self.client.embeddings.create(model=model, input=batch, encoding_format="float")
            out.extend(item.embedding for item in sorted(resp.data, key=lambda d: d.index))
        return np.asarray(out, dtype=np.float32)          # 정규화하지 않음 (원본 그대로)

    def embed_passages(self, texts: list[str]) -> np.ndarray:
        return self._embed(texts, config.EMBED_PASSAGE_MODEL)

    def embed_queries(self, texts: list[str]) -> np.ndarray:
        missing = [t for t in dict.fromkeys(texts) if t not in self._cache]
        if missing:
            vecs = self._embed(missing, config.EMBED_QUERY_MODEL)
            with self._lock:
                self._cache.update(zip(missing, vecs))
        return np.stack([self._cache[t] for t in texts])


class MockEmbedder:
    """API 없이 돌려보는 해시 기반 글자 n-gram 임베딩 (오프라인 배관 시험용, 성능 비교에 쓰지 말 것).

    dim=1024로 만들면 실제 Chroma 컬렉션(1024차원)에 질의할 수 있다 (run.py --mock). 결과 순위는 의미 없음.
    """

    model_id = "mock-hash-512"

    def __init__(self, dim: int = 512):
        self.dim = dim
        if dim != 512:
            self.model_id = f"mock-hash-{dim}"

    def _vec(self, text: str) -> np.ndarray:
        v = np.zeros(self.dim, dtype=np.float32)
        t = "".join(text.split())
        for n in (1, 2, 3):
            for i in range(len(t) - n + 1):
                v[zlib.crc32(t[i:i + n].encode("utf-8")) % self.dim] += 1.0
        return v

    def embed_passages(self, texts: list[str]) -> np.ndarray:
        return np.stack([self._vec(t) for t in texts])

    embed_queries = embed_passages


def make_embedder(mock: bool = False, mock_dim: int = 512):
    return MockEmbedder(mock_dim) if mock else UpstageEmbedder()
