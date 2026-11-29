"""gen_hybrid_law: gen_hybrid에서 법 문제만 시스템 프롬프트를 바꾼 변형.

법 문제 판정 (LLM 호출 없음): 질문(본문+보기)에 법률 키워드가 서로 다른 종류로 2개 이상 나오면 법 문제.
  키워드: defendant, plaintiff, court, statute, contract, tort, constitutional, admissible, jurisdiction,
          negligence 와 hearsay, felony, prosecut-, testimony, liable, appellate, lawsuit/sue, breach, ordinance
  (복수형·파생형 포함: courts, statutory, inadmissible, negligent, tortious …)
  단, 질문이 'This question refers to the following information'으로 시작하면(사료 지문형) 법 문제로 보지 않는다.
  입력 CSV의 subject 열은 쓰지 않는다 (평가 입력에는 없음).

법 문제면 시스템 프롬프트만 SYSTEM_LAW로 바꾼다:
  ① 쟁점 한 줄 ② 적용 법리와 요건 ③ 사실관계를 요건에 하나씩 대입 ④ 보기마다 맞고 틀린 이유 한 줄 ⑤ [ANSWER]
  출력 형식 규칙(prompts.OUTPUT_RULE)과 '반드시 하나 고르기' 지시는 SYSTEM_GENERAL과 같다.
  추론 호출에는 gen_hybrid처럼 BRIEF_THINKING을 붙이고, 추론 없는 재시도(plain)에는 붙이지 않는다.
법 문제가 아니면 gen_hybrid와 완전히 같다 (같은 프롬프트·파라미터·호출 순서).
LLM 호출·재시도 방식(low 추론 1회 → 답이 비면 추론 없이 1회)은 gen_hybrid와 같다.

기록: pred.info["is_law"], pred.info["law_keywords"] (찾은 키워드 종류)
"""
from __future__ import annotations

import re
from collections import Counter

from .. import prompts
from ..answer import extract_letter
from .base import Prediction
from .mmlu_exp import BRIEF_THINKING, SYSTEM_GENERAL, GenHybrid, _user

LAW_MIN_KEYWORDS = 2

# 종류 이름 → 정규식 (같은 종류가 여러 번 나와도 1개로 센다)
LAW_KEYWORDS: dict[str, str] = {
    "defendant": r"defendants?",
    "plaintiff": r"plaintiffs?",
    "court": r"courts?",
    "statute": r"statutes?|statutory",
    "contract": r"contracts?|contractual",
    "tort": r"torts?|tortious",
    "constitutional": r"constitutional(?:ly|ity)?|unconstitutional(?:ly)?",
    "admissible": r"(?:in)?admissib(?:le|ility)",
    "jurisdiction": r"jurisdictions?|jurisdictional",
    "negligence": r"negligen(?:ce|t|tly)",
    "hearsay": r"hearsay",
    "felony": r"felony|felonies",
    "prosecute": r"prosecut(?:e|ed|ion|or|ors)",
    "testimony": r"testimony|testif(?:y|ied|ies)",
    "liable": r"liable|liability",
    "appellate": r"appellate|appeals? court",
    "lawsuit": r"lawsuits?|sue[sd]?|suing",
    "breach": r"breach(?:ed|es)?",
    "ordinance": r"ordinances?",
}
_LAW_RES = {k: re.compile(rf"\b(?:{p})\b", re.IGNORECASE) for k, p in LAW_KEYWORDS.items()}


def law_keywords(text: str) -> list[str]:
    return [k for k, r in _LAW_RES.items() if r.search(text or "")]


# 사료 지문형(역사) 문항: 옛 법령·판결문을 인용해 법률 키워드가 나와도 법 문제로 보지 않는다
# (dev_mmlu88 M-HIS-05045 펜실베이니아 법, M-HIS-05017).
_SOURCE_PASSAGE_PREFIX = "this question refers to the following information"


def is_law_question(q) -> tuple[bool, list[str]]:
    found = law_keywords(q.render())
    if (q.stem or "").lstrip().lower().startswith(_SOURCE_PASSAGE_PREFIX):
        return False, found
    return len(found) >= LAW_MIN_KEYWORDS, found


SYSTEM_LAW = (
    "You are a world-class expert in law, answering a difficult multiple-choice exam question.\n"
    "Answer in this order:\n"
    "1. Issue: state in one line the legal issue the question turns on.\n"
    "2. Rule: state the governing legal rule or doctrine and list its elements or requirements.\n"
    "3. Application: apply the facts to each element, one element at a time.\n"
    "4. Options: for each option, give one line on why it is right or wrong.\n"
    "5. Finish with the answer line.\n"
    "Exactly one option is correct. Even if you are unsure, you must pick the single most likely option; "
    "never answer 'none', 'X' or leave it blank.\n"
    + prompts.OUTPUT_RULE
)
assert SYSTEM_GENERAL.endswith(prompts.OUTPUT_RULE) and SYSTEM_LAW.endswith(prompts.OUTPUT_RULE)


class GenHybridLaw(GenHybrid):
    name = "gen_hybrid_law"

    def describe(self) -> dict:
        return {**super().describe(), "law_min_keywords": LAW_MIN_KEYWORDS, "law_keywords": list(LAW_KEYWORDS)}

    def solve_general(self, q, llm) -> Prediction:
        is_law, found = is_law_question(q)
        if not is_law:
            pred = super().solve_general(q, llm)           # gen_hybrid와 완전히 같은 경로
        else:
            pred = self._solve_with(q, llm, SYSTEM_LAW)
        pred.info.update(is_law=is_law, law_keywords=found)
        return pred

    def _solve_with(self, q, llm, system: str) -> Prediction:
        """GenHybrid.solve_general과 같은 흐름에서 시스템 프롬프트만 바꾼 것."""
        votes, outs, used_plain = [], [], False
        sys_reason = system + BRIEF_THINKING
        for i in range(self.n_reason):
            params = dict(self.reason_params)
            if i > 0:
                params["temperature"] = 0.7
            out = llm.chat([{"role": "system", "content": sys_reason}, {"role": "user", "content": _user(q)}],
                           tag=f"reason{i + 1}", **params)
            outs.append(out)
            letter, _ = extract_letter(out, q.letters)
            if letter:
                votes.append(letter)
        if not votes and llm.remaining > 0:
            used_plain = True
            out = llm.chat([{"role": "system", "content": system}, {"role": "user", "content": _user(q)}],
                           tag="plain", **self.plain_params)
            outs.append(out)
            letter, _ = extract_letter(out, q.letters)
            if letter:
                votes.append(letter)
        if not votes:
            return Prediction(None, outs[-1], "none", info={"votes": [], "used_plain": used_plain})
        counts = Counter(votes)
        top = max(counts.values())
        winner = next(v for v in votes if counts[v] == top)
        return Prediction(winner, outs[-1], "vote" if len(votes) > 1 else "single",
                          info={"votes": votes, "used_plain": used_plain})
