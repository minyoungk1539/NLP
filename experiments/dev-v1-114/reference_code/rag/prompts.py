"""Baseline v0 프롬프트. 문구는 기존 기본 프롬프트를 그대로 옮긴 것이다 (바꾸지 않음).

- 학칙 경로: SYSTEM_RAG (팀 공용 기본 RAG 프롬프트, 기존 rag/prompts.py)
- 외부 Corpus 경로: SYSTEM_RAG_EXT (SYSTEM_RAG에서 구절 출처 문장만 '학칙' → '위키백과·공개 교재'로 바꾼 것,
  기존 rag/pipelines/extdb_exp.py의 routed_extdb에서 쓰던 문구 그대로)
- user prompt = 검색 청크(Context) + 질문 + 선택지 + 유효한 선택지 글자
"""
from __future__ import annotations

from .parser import Question

OUTPUT_RULE = (
    "Finish your reply with exactly one final line of the form [ANSWER]: (X), "
    "where X is one of the valid option letters. Do not write the [ANSWER] tag anywhere else."
)

SYSTEM_RAG = (
    "You are a careful expert who answers multiple-choice questions. "
    "Questions may be written in Korean or English. "
    "You are given passages retrieved from the Ewha Womans University regulations (이화여자대학교 학칙). "
    "Use them when they are relevant to the question; if they are not relevant, rely on your own knowledge. "
    "Reason briefly, then give your final choice.\n"
    + OUTPUT_RULE
)

SYSTEM_RAG_EXT = (
    "You are a careful expert who answers multiple-choice questions. "
    "Questions may be written in Korean or English. "
    "You are given passages retrieved from reference texts (Wikipedia articles and open university textbooks). "
    "Use them when they are relevant to the question; if they are not relevant, rely on your own knowledge. "
    "Reason briefly, then give your final choice.\n"
    + OUTPUT_RULE
)


def valid_letters_line(q: Question) -> str:
    return "Valid letters: " + ", ".join(q.letters)


def format_context(hits) -> str:
    """학칙 청크: '[순위] (학칙 p.쪽)\\n본문'."""
    parts = []
    for h in hits:
        c = h.chunk
        pages = f"p.{c.page_start}" if c.page_start == c.page_end else f"p.{c.page_start}-{c.page_end}"
        parts.append(f"[{h.rank}] (학칙 {pages})\n{c.text}")
    return "\n\n".join(parts)


def format_ext_context(passages: list[dict]) -> str:
    """외부 Corpus 청크: '[순위] 문서 제목\\n본문'."""
    return "\n\n".join(f"[{i + 1}] {p['title']}\n{p['text']}" for i, p in enumerate(passages))


def user_rag(q: Question, hits) -> str:
    return f"Context:\n{format_context(hits)}\n\nQuestion:\n{q.render()}\n\n{valid_letters_line(q)}"


def user_rag_ext(q: Question, passages: list[dict]) -> str:
    return f"Context:\n{format_ext_context(passages)}\n\nQuestion:\n{q.render()}\n\n{valid_letters_line(q)}"
