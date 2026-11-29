"""gen_hybrid_law_force: gen_hybrid_law에서 키워드 판정 없이 모든 문항을 법 문제로 푸는 변형.

eval_mmlu500에서 키워드 판정은 law 100문항 중 52개만 잡았다 (다른 과목 오탐 0/400).
법 프롬프트(SYSTEM_LAW) 자체의 효과를 키워드 재현율과 떼어서 보려고 만든 것: eval_law100.csv처럼
법 문항만 있는 입력에서 gen_hybrid_law와 비교하면 키워드가 놓친 48개에도 법 프롬프트를 쓴 결과를 볼 수 있다.

gen_hybrid_law와 다른 점은 판정뿐이다.
  - 일반(MMLU) 경로의 모든 문항을 SYSTEM_LAW로 푼다 (호출 흐름·파라미터·BRIEF_THINKING은 gen_hybrid_law의 법 경로와 같음)
  - 학칙 경로는 바뀌지 않는다 (라우팅에서 학칙으로 간 문항은 routed와 같이 푼다)
기록
  pred.info["is_law"]              : 항상 True
  pred.info["law_keywords"]        : gen_hybrid_law와 같은 키워드 검사 결과 (판정에는 안 씀)
  pred.info["is_law_by_keywords"]  : gen_hybrid_law였다면 법으로 판정했을지 (분석용)
"""
from __future__ import annotations

from .base import Prediction
from .gen_hybrid_law import SYSTEM_LAW, GenHybridLaw, is_law_question


class GenHybridLawForce(GenHybridLaw):
    name = "gen_hybrid_law_force"

    def describe(self) -> dict:
        return {**super().describe(), "force_law": True}

    def solve_general(self, q, llm) -> Prediction:
        by_keywords, found = is_law_question(q)
        pred = self._solve_with(q, llm, SYSTEM_LAW)
        pred.info.update(is_law=True, law_keywords=found, is_law_by_keywords=by_keywords)
        return pred
