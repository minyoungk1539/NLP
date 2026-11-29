"""final: 학칙 문항은 ewha_xref_v2(+ 3회 다수결), 전문지식(MMLU) 문항은 gen_hybrid_cont로 푼다.

두 클래스 코드는 고치지 않고 다중 상속으로 조합한다.
  - setup          : EwhaXref.setup (조 위치표) → RoutedRAG.setup (기본 인덱스 ewha_article) → RAGBaseline.setup
  - solve_general  : GenHybridCont.solve_general (reason → cont → plain, 최대 3회). 바꾼 것 없음.
                     MRO상 EwhaPromptV2.solve_general이 먼저 잡히므로 명시적으로 지정한다.
  - predict        : EwhaXref.predict와 같은 검색·라우팅·상호참조·프롬프트. 학칙 경로만 아래처럼 바꿨다.

학칙 경로 (ewha_xref_v2와 다른 점)
  1. 검색·상호참조는 한 번만 하고, 같은 메시지로 EWHA_N_VOTES(3)번 푼다 (ewha_params 그대로, temperature 0).
  2. 각 응답의 마지막 [ANSWER] 줄에 보기 글자가 2개 이상이면(예: "[ANSWER]: A, B, D") 답이 없는 것으로 본다.
     (extract_letter는 이 줄에서 첫 글자 A를 뽑아 버린다: ewha47_final_3의 S-010)
  3. 다수결. 동점이면 먼저 나온 답. 3번 모두 답이 없을 때만 ewha_prompt_v2와 같은 답 재질문을 1번 보낸다
     (마지막 응답을 이어 붙이고 답 한 줄만 묻는다. 마지막 응답이 비었으면 같은 요청을 한 번 더). 최대 4회 호출.
기록: pred.info["votes"] (3번의 답, 답 없으면 None), ["multi_letter_calls"] (글자 여러 개로 무효 처리된 호출 번호),
      ["retry"], ["retrieved"], ["xref"], ["route"], ["route_reason"]
"""
from __future__ import annotations

import re
from collections import Counter

from ..answer import extract_letter
from .base import Prediction
from .ewha_prompt_v2 import SYSTEM_EWHA_V2, clean_hits, retry_instruction
from .ewha_xref import user_rag_xref
from .ewha_xref_v2 import EwhaXrefV2
from .gen_hybrid_cont import GenHybridCont

EWHA_N_VOTES = 3

_ANSWER_LINE_RE = re.compile(r"\[ANSWER\]\s*:?(.*)$", re.IGNORECASE | re.MULTILINE)
# 태그 뒤가 '보기 글자와 구분자'로만 이루어진 경우: "A, B, D", "(A), (C)", "B and D", "A/B", "(A) (B)"
_MULTI_RE = re.compile(r"^\s*\(?([A-J])\)?(?:\s*(?:,|/|&|\band\b|\bor\b|\s)\s*\(?[A-J]\)?)+\s*\.?\s*$")
_LETTER_RE = re.compile(r"[A-J]")


def multi_letter_answer(text: str | None, letters: list[str]) -> list[str] | None:
    """마지막 [ANSWER] 줄에 서로 다른 보기 글자가 2개 이상이면 그 글자들, 아니면 None."""
    tags = _ANSWER_LINE_RE.findall(text or "")
    if not tags:
        return None
    rest = tags[-1].strip()
    if not _MULTI_RE.match(rest):
        return None
    found = list(dict.fromkeys(c for c in _LETTER_RE.findall(rest) if c in letters))
    return found if len(found) >= 2 else None


def extract_single(text: str | None, letters: list[str]) -> tuple[str | None, str]:
    """extract_letter와 같되, [ANSWER] 줄에 글자가 여러 개면 답 없음('multi')으로 본다."""
    if multi_letter_answer(text, letters):
        return None, "multi"
    return extract_letter(text, letters)


class Final(EwhaXrefV2, GenHybridCont):
    name = "final"
    solve_general = GenHybridCont.solve_general
    ewha_n_votes = EWHA_N_VOTES

    def describe(self) -> dict:
        return {**super().describe(), "ewha_solver": EwhaXrefV2.name, "general_solver": GenHybridCont.name,
                "ewha_n_votes": self.ewha_n_votes, "ewha_multi_letter_invalid": True}

    def predict(self, q, llm) -> Prediction:
        qvec = self.embedder.embed_queries([q.render()])[0]
        hits = self.index.search(qvec, self.top_k)
        route, why = self.route(q, hits)
        if route != "ewha":                                  # EwhaXref.predict의 일반 경로와 같음
            pred = self.solve_general(q, llm)
            pred.info.update(route=route, route_reason=why)
            return pred

        xhits, xinfo = self.xref_hits(q, hits, qvec)
        messages = [{"role": "system", "content": SYSTEM_EWHA_V2},
                    {"role": "user", "content": user_rag_xref(q, clean_hits(hits), clean_hits(xhits))}]
        pred = self.solve_ewha_votes(q, llm, messages)
        pred.info["retrieved"] = [h.brief() for h in hits] + [{**h.brief(), "xref": True} for h in xhits]
        pred.info["xref"] = xinfo
        pred.info.update(route=route, route_reason=why)
        return pred

    def solve_ewha_votes(self, q, llm, messages: list[dict]) -> Prediction:
        outs, votes, methods, multi = [], [], [], []
        for i in range(self.ewha_n_votes):
            out = llm.chat(messages, tag=f"answer{i + 1}", **self.ewha_params)
            letter, method = extract_single(out, q.letters)
            outs.append(out)
            votes.append(letter)
            methods.append(method)
            if method == "multi":
                multi.append(i + 1)
        info = {"votes": votes, "vote_methods": methods, "multi_letter_calls": multi, "retry": False}

        valid = [v for v in votes if v]
        if valid:
            counts = Counter(valid)
            top = max(counts.values())
            winner = next(v for v in valid if counts[v] == top)       # 동점이면 먼저 나온 답
            k = votes.index(winner)
            return Prediction(winner, outs[k], f"vote_{methods[k]}", info=info)

        if llm.remaining <= 0:
            return Prediction(None, outs[-1], "none", info=info)
        last = outs[-1]
        if last and last.strip():
            retry_msgs = messages + [{"role": "assistant", "content": last},
                                     {"role": "user", "content": retry_instruction(q)}]
        else:
            retry_msgs = messages
        out2 = llm.chat(retry_msgs, tag="answer_retry", **{**self.ewha_params, **self.retry_params})
        letter2, method2 = extract_single(out2, q.letters)
        info.update(retry=True, retry_letter=letter2, retry_extract_method=method2)
        return Prediction(letter2, f"{last}\n\n--- retry ---\n{out2}", f"retry_{method2}", info=info)
