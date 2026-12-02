"""gen_hybrid_force: gen_hybrid_cont에서 2차 호출의 지시문만 origin/oesnooy nr_recovery.py의 FORCE와 같은 뜻으로 바꾼 변형.

  cont  : "cut off before you finished … correct anything in it that is wrong, briefly summarize your conclusion"
          + <interrupted_analysis>
  force : "unverified draft that may contain errors … Do not restart the derivation.
          State your choice in one or two sentences" + <previous_reasoning>

나머지는 gen_hybrid_cont와 같다.
  1차 reason : SYSTEM_GENERAL + BRIEF_THINKING, reason_params (low, 4096, temp 0)
  2차 force  : 답이 없고 reasoning이 있으면. SYSTEM_GENERAL, cont_params (none, 4096, temp 0). tag="cont"
               (calls.jsonl·solve_route를 gen_hybrid_cont와 같은 이름으로 비교하려고 tag와 경로 이름은 그대로 둔다)
  3차 plain  : gen_hybrid의 plain retry, plain_params
  기록      : solve_route (reason / cont / plain / none), reason_finish_reason, reasoning_chars, votes, used_plain

nr_recovery.py와 다른 점 (지시문 외의 구조는 gen_hybrid_cont를 따랐다)
  - 원래 user 메시지 뒤에 붙이는 대신 cont처럼 _user(q) 뒤에 붙인다 (외부 검색 Context가 없으므로 내용은 같은 꼴).
  - 직전 호출의 보이는 응답(<previous_visible_response>)은 넣지 않는다 (cont도 넣지 않음).
  - 시스템 프롬프트는 1차와 같은 것이 아니라 cont와 같이 SYSTEM_GENERAL.
  - 끝의 Valid letters 줄은 _user(q)에 이미 있으므로 다시 붙이지 않는다.
gen_hybrid_cont.solve_general은 모듈 함수 cont_user를 직접 부르므로, 기존 파일을 고치지 않으려고
solve_general을 그대로 옮기고 2차 user 메시지 함수만 force_user로 바꿨다.
"""
from __future__ import annotations

from ..answer import extract_letter
from .base import Prediction
from .gen_hybrid_cont import GenHybridCont
from .mmlu_exp import BRIEF_THINKING, SYSTEM_GENERAL, _user

FORCE_PREAMBLE = (
    "PREVIOUS ATTEMPTS (unverified intermediate result)\n"
    "Previous attempts at this question stopped before giving a valid final answer. The latest reasoning is below. "
    "Treat it as an unverified draft that may contain errors."
)
FORCE_INSTRUCTION = (
    "Instructions: This is the final attempt. Based on the previous reasoning, you MUST now choose exactly one of the "
    "valid options. Do not restart the derivation. State your choice in one or two sentences and end with the required "
    "[ANSWER]: (X) line, where X is one of the valid letters."
)


def force_user(q, reasoning: str) -> str:
    return (f"{_user(q)}\n\n---\n{FORCE_PREAMBLE}\n<previous_reasoning>\n{reasoning}\n</previous_reasoning>\n\n"
            f"{FORCE_INSTRUCTION}")


class GenHybridForce(GenHybridCont):
    name = "gen_hybrid_force"

    def describe(self) -> dict:
        return {**super().describe(), "second_call_prompt": "force (nr_recovery FORCE)"}

    def solve_general(self, q, llm) -> Prediction:
        info = {"solve_route": "none", "reason_finish_reason": None, "reasoning_chars": None,
                "votes": [], "used_plain": False}

        # 1차: gen_hybrid_cont와 같음
        out = llm.chat([{"role": "system", "content": SYSTEM_GENERAL + BRIEF_THINKING},
                        {"role": "user", "content": _user(q)}], tag="reason1", **self.reason_params)
        reasoning = getattr(llm, "last_reasoning", None)
        finish = getattr(llm, "last_finish_reason", None)
        info.update(reason_finish_reason=finish, reasoning_chars=None if reasoning is None else len(reasoning))
        letter, _ = extract_letter(out, q.letters)
        if letter:
            return self._done(letter, out, "reason", info)

        # 2차: 지시문만 FORCE (나머지는 cont와 같음)
        if reasoning and reasoning.strip() and llm.remaining > 0:
            out = llm.chat([{"role": "system", "content": SYSTEM_GENERAL},
                            {"role": "user", "content": force_user(q, reasoning)}], tag="cont", **self.cont_params)
            letter, _ = extract_letter(out, q.letters)
            if letter:
                return self._done(letter, out, "cont", info)

        # 3차: gen_hybrid_cont와 같음
        if llm.remaining > 0:
            info["used_plain"] = True
            out = llm.chat([{"role": "system", "content": SYSTEM_GENERAL}, {"role": "user", "content": _user(q)}],
                           tag="plain", **self.plain_params)
            letter, _ = extract_letter(out, q.letters)
            if letter:
                return self._done(letter, out, "plain", info)
        return Prediction(None, out, "none", info=info)
