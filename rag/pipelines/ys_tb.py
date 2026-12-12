"""세 번째 표(결정표) 낭비 고치기 (12/04, 아영). 태희 ys.py 위에 얹는다. ys.py는 고치지 않는다.

발견 (fresh 420, ys_sc_perm_fx 1회 로그):
  두 표가 갈린 98문항 중 66문항(67%)에서 세 번째 표가 None이었다.
  1·2번째 표가 둘 다 잘려 강제 답변까지 쓰면 호출 4회 → 세 번째 표는 마지막 1회뿐이라
  reasoning low로 풀다 또 잘리고, 강제 답변할 호출이 없어 답이 없다 → 동률이면 1번째 표로 감.
  그 66문항에서 1번째 표 정답 18, 2번째 표 정답 22 (결정표가 있으면 고를 여지가 있음).

변경: 세 번째 표를 낼 때 남은 호출이 1회뿐이면, 그 호출만 reasoning none으로 푼다 (잘리지 않고 바로 답함).
그 외(1·2번째 표, 호출 여유가 있는 세 번째 표, 학칙)는 ys_sc_perm_fx와 완전히 같다.
"""
from __future__ import annotations

from .ys import YS_VARIANTS

_BASE = next(c for c in YS_VARIANTS if c.name == "ys_sc_perm_fx")


class YSScPermFxTB(_BASE):
    name = "ys_sc_perm_fx_tb"

    def _solve(self, llm, q, system, user, effort, temperature, tag):
        if tag == "answer2" and llm.remaining <= 1:
            effort = "none"
        return _BASE._solve(self, llm, q, system, user, effort, temperature, tag)


TB_VARIANTS = [YSScPermFxTB]
