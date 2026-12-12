"""근접 오답 겨냥 변형 (12/03, 아영). 태희 ys.py 위에 얹는다. ys.py는 고치지 않는다.

근거: ys_repro 오답 128개 원인 판정에서 '근접 오답'(부분적으로 맞는 선택지, 정답은 더 정확한 교과서 표현) 19개(15%).
가설: 풀이 시스템 프롬프트에 "부분적으로 맞는 보기보다 질문에 가장 완전·정확하게 답하는 보기"를 고르라는
      한 문장을 넣으면 근접 오답이 줄어든다.

바뀐 것: MMLU 풀이의 시스템 프롬프트(SYSTEM_NOCTX)에 PREC 한 문장 추가. 강제 답변도 같은 시스템을 쓴다.
그대로: 학칙 분기, 호출 수, 다수결·순서 바꾸기, 추론 설정(low, t=0, 4096).

  ys_noctx_fx_prec  = ys_noctx_fx  + PREC  (1회 풀이, 비교용 · 빠름)
  ys_sc_perm_fx_prec = ys_sc_perm_fx + PREC (팀 최종안 + PREC)
"""
from __future__ import annotations

from .ys import SYSTEM_NOCTX, YS_VARIANTS

_ANCHOR = "Reason briefly, then give your final choice.\n"
assert _ANCHOR in SYSTEM_NOCTX, "SYSTEM_NOCTX 문구가 바뀌었다"

PREC = ("Several options may be partly correct or true in general. Choose the option that answers exactly what is "
        "asked most completely and precisely (the standard textbook answer), not one that is merely true, "
        "too broad, or only partially right.\n")
SYSTEM_NOCTX_PREC = SYSTEM_NOCTX.replace(_ANCHOR, _ANCHOR + PREC)


def _prec(base_name: str, name: str):
    base = next(c for c in YS_VARIANTS if c.name == base_name)

    def _solve(self, llm, q, system, user, effort, temperature, tag):
        if system == SYSTEM_NOCTX:
            system = SYSTEM_NOCTX_PREC
        return base._solve(self, llm, q, system, user, effort, temperature, tag)

    return type(f"YS_{name}", (base,), {"name": name, "_solve": _solve})


PREC_VARIANTS = [
    _prec("ys_noctx_fx", "ys_noctx_fx_prec"),
    _prec("ys_sc_perm_fx", "ys_sc_perm_fx_prec"),
]
