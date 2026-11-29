"""final: 학칙 문항은 ewha_xref_v2, 전문지식(MMLU) 문항은 gen_hybrid_cont로 푼다.

두 클래스 코드는 고치지 않고 다중 상속으로 조합한다.
  - predict        : EwhaXrefV2 (= EwhaXref.predict). 라우팅(RoutedRAG.route) → 학칙이면 조 상호참조를 붙여
                     SYSTEM_EWHA_V2로 풀고 답이 없으면 한 번 더 묻는다. 일반이면 self.solve_general.
  - solve_general  : GenHybridCont.solve_general (reason → cont → plain, 최대 3회).
                     MRO상 EwhaPromptV2.solve_general이 먼저 잡히므로 명시적으로 지정한다.
  - setup          : EwhaXref.setup (조 위치표) → RoutedRAG.setup (기본 인덱스 ewha_article) → RAGBaseline.setup
  - reason/plain/cont_params는 GenHybrid·GenHybridCont의 클래스 속성을 그대로 쓴다.
"""
from __future__ import annotations

from .ewha_xref_v2 import EwhaXrefV2
from .gen_hybrid_cont import GenHybridCont


class Final(EwhaXrefV2, GenHybridCont):
    name = "final"
    predict = EwhaXrefV2.predict
    solve_general = GenHybridCont.solve_general

    def describe(self) -> dict:
        return {**super().describe(), "ewha_solver": EwhaXrefV2.name, "general_solver": GenHybridCont.name}
