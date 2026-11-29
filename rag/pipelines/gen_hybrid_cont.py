"""gen_hybrid_cont: gen_hybrid에서 잘린 reasoning을 버리지 않고 이어받는 변형.

probe_reasoning.py(ahyoung/archive)로 보니 Solar는 추론 내용을 message.reasoning에 돌려주고, 4096 토큰을 추론에 다 쓰면
content가 비고 finish_reason=length가 된다 (law100에서 72–83%가 이렇게 plain으로 넘어감).

  1차 reason : gen_hybrid와 똑같은 추론 호출 (SYSTEM_GENERAL + BRIEF_THINKING, low, 4096, temp 0). 답이 나오면 끝.
  2차 cont   : 1차가 잘렸거나(finish_reason=length) 답이 없고 reasoning 텍스트가 있으면,
               추론 없이(reasoning_effort none, 4096, temp 0) 문제 + 끊긴 분석 전문을 주고 바로잡아 결론을 내게 한다.
               시스템 프롬프트는 SYSTEM_GENERAL 그대로 (출력 형식 규칙 OUTPUT_RULE 포함).
  3차 plain  : 그래도 답이 없으면 gen_hybrid의 plain retry 그대로. 최대 3회 호출.
  1차가 잘렸어도 content에서 답이 나오면 1차 답을 쓴다.

기록: pred.info["solve_route"] (reason / cont / plain / none), ["reason_finish_reason"], ["reasoning_chars"]
      + gen_hybrid와 같은 votes, used_plain
      ※ info["route"]는 라우터가 ewha/general을 덮어써서 쓰므로 이름을 solve_route로 달리했다.
"""
from __future__ import annotations

from ..answer import extract_letter
from .base import Prediction
from .mmlu_exp import BRIEF_THINKING, SYSTEM_GENERAL, GenHybrid, _user

CONT_INSTRUCTION = (
    "Below is your own analysis of this question, which was cut off before you finished. "
    "Read it, correct anything in it that is wrong, briefly summarize your conclusion, "
    "and then choose exactly one option."
)


def cont_user(q, reasoning: str) -> str:
    return f"{_user(q)}\n\n{CONT_INSTRUCTION}\n\n<interrupted_analysis>\n{reasoning}\n</interrupted_analysis>"


class GenHybridCont(GenHybrid):
    name = "gen_hybrid_cont"
    cont_params = {"max_tokens": 4096, "reasoning_effort": "none", "temperature": 0.0}

    def describe(self) -> dict:
        return {**super().describe(), "cont_params": self.cont_params}

    def solve_general(self, q, llm) -> Prediction:
        info = {"solve_route": "none", "reason_finish_reason": None, "reasoning_chars": None,
                "votes": [], "used_plain": False}

        # 1차: gen_hybrid와 같은 추론 호출
        out = llm.chat([{"role": "system", "content": SYSTEM_GENERAL + BRIEF_THINKING},
                        {"role": "user", "content": _user(q)}], tag="reason1", **self.reason_params)
        reasoning = getattr(llm, "last_reasoning", None)
        finish = getattr(llm, "last_finish_reason", None)
        info.update(reason_finish_reason=finish, reasoning_chars=None if reasoning is None else len(reasoning))
        letter, _ = extract_letter(out, q.letters)
        if letter:
            return self._done(letter, out, "reason", info)

        # 2차: 끊긴 reasoning을 이어받아 결론 내기
        if reasoning and reasoning.strip() and llm.remaining > 0:
            out = llm.chat([{"role": "system", "content": SYSTEM_GENERAL},
                            {"role": "user", "content": cont_user(q, reasoning)}], tag="cont", **self.cont_params)
            letter, _ = extract_letter(out, q.letters)
            if letter:
                return self._done(letter, out, "cont", info)

        # 3차: gen_hybrid의 plain retry
        if llm.remaining > 0:
            info["used_plain"] = True
            out = llm.chat([{"role": "system", "content": SYSTEM_GENERAL}, {"role": "user", "content": _user(q)}],
                           tag="plain", **self.plain_params)
            letter, _ = extract_letter(out, q.letters)
            if letter:
                return self._done(letter, out, "plain", info)
        return Prediction(None, out, "none", info=info)

    @staticmethod
    def _done(letter: str, out: str, route: str, info: dict) -> Prediction:
        info.update(solve_route=route, votes=[letter])
        return Prediction(letter, out, "single", info=info)
