"""의존성 없는 BM25 (개선 실험 E3: 하이브리드 검색).

토큰: 한글은 글자 2-gram, 영문·숫자는 단어 단위, 그리고 "제35조" 같은 조문 번호는 통째로 하나 더.
형태소 분석기 없이도 "계절학기", "6학점", "제35조"처럼 정확한 표현 매칭에 강하다.
"""
from __future__ import annotations

import math
import re
from collections import Counter

_ARTICLE_TOKEN_RE = re.compile(r"제\s*\d+\s*조(?:\s*의\s*\d+)?")
_WORD_RE = re.compile(r"[A-Za-z]+|\d+(?:\.\d+)?")
_HANGUL_RUN_RE = re.compile(r"[가-힣]+")


def tokenize(text: str) -> list[str]:
    toks = [re.sub(r"\s+", "", m) for m in _ARTICLE_TOKEN_RE.findall(text)]
    toks += [w.lower() for w in _WORD_RE.findall(text)]
    for run in _HANGUL_RUN_RE.findall(text):
        if len(run) == 1:
            toks.append(run)
        toks += [run[i:i + 2] for i in range(len(run) - 1)]
    return toks


class BM25:
    def __init__(self, docs: list[str], k1: float = 1.5, b: float = 0.75):
        self.k1, self.b = k1, b
        self.tfs = [Counter(tokenize(d)) for d in docs]
        self.lens = [sum(tf.values()) for tf in self.tfs]
        self.avg = sum(self.lens) / max(1, len(self.lens))
        df = Counter()
        for tf in self.tfs:
            df.update(tf.keys())
        n = len(docs)
        self.idf = {t: math.log(1 + (n - f + 0.5) / (f + 0.5)) for t, f in df.items()}

    def scores(self, query: str) -> list[float]:
        q = Counter(tokenize(query))
        out = []
        for tf, ln in zip(self.tfs, self.lens):
            s = 0.0
            for t, qf in q.items():
                f = tf.get(t)
                if f:
                    s += self.idf[t] * f * (self.k1 + 1) / (f + self.k1 * (1 - self.b + self.b * ln / self.avg))
            out.append(s)
        return out


def rrf(rankings: list[list[int]], k: int = 60) -> list[tuple[int, float]]:
    """Reciprocal Rank Fusion. rankings: 문서 인덱스 순위 목록들 → (문서, 점수) 내림차순."""
    score: dict[int, float] = {}
    for ranking in rankings:
        for r, doc in enumerate(ranking):
            score[doc] = score.get(doc, 0.0) + 1.0 / (k + r + 1)
    return sorted(score.items(), key=lambda x: -x[1])
