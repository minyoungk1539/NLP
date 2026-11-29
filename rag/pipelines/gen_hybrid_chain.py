"""gen_hybrid_chain: gen_hybrid_cont에서 잘린 reasoning을 '추론을 켠 채로' 최대 두 번 더 이어 가게 한 변형.

  1차 reason  : gen_hybrid와 똑같은 추론 호출 (SYSTEM_GENERAL + BRIEF_THINKING, low, 4096, temp 0).
  2·3차 chain : 답이 없고 reasoning이 있으면, 같은 시스템 프롬프트·같은 추론 설정(low, 4096)으로
                문제 + CHAIN_INSTRUCTION + 지금까지의 reasoning 전부(<analysis_so_far>)를 넣어 이어 생각하게 한다.
                답이 나오면 멈춘다.
  4차 cont    : 그래도 답이 없으면 gen_hybrid_cont의 2차 호출과 똑같이 (추론 끔, cont_user, SYSTEM_GENERAL)
                지금까지의 reasoning 전부를 넣고 정리해 답하게 한다.
  5차 plain   : 그래도 없으면 gen_hybrid의 plain retry. 최대 5회 (= 문항당 한도).
  '지금까지의 reasoning' = 각 호출의 message.reasoning (+ 답 없이 끝난 content가 있으면 그것도) 을 순서대로 이은 것.
  reasoning이 한 번도 안 왔으면 이어 갈 것이 없으므로 바로 plain으로 간다.

입력 길이 제한: 이어 붙인 reasoning이 MAX_INPUT_TOKENS(3만)를 넘을 것 같으면 앞부분을 잘라 낸다.
  토큰 수는 글자 수 / CHARS_PER_TOKEN 으로 어림한다. probe에서 영어 추론은 4095토큰 ≈ 20,429자(약 5자/토큰)였고,
  한글이 섞이면 더 짧아지므로 보수적으로 3자/토큰으로 잡는다. 문제·지시문 길이도 빼고 계산한다.

기록: pred.info["answer_call"]      답이 나온 호출 번호 (1–5, 없으면 None)
      pred.info["solve_route"]      reason / chain2 / chain3 / cont / plain / none
      pred.info["call_tags"], ["call_finish_reasons"], ["call_reasoning_chars"]  호출별
      pred.info["trimmed_calls"]    앞부분을 잘라 낸 호출 번호
      + reason_finish_reason, reasoning_chars(1차), votes, used_plain (gen_hybrid_cont와 같은 이름)
"""
from __future__ import annotations

from ..answer import extract_letter
from .base import Prediction
from .gen_hybrid_cont import GenHybridCont, cont_user
from .mmlu_exp import BRIEF_THINKING, SYSTEM_GENERAL, _user

CHAIN_INSTRUCTION = (
    "Below is your own analysis of this question so far. Continue from where it stops, finish your thinking, "
    "and choose exactly one option. Do not repeat points that have already been examined."
)
MAX_INPUT_TOKENS = 30000
CHARS_PER_TOKEN = 3.0
TRIM_MARK = "[... earlier part of the analysis omitted ...]\n"
N_CHAIN = 2                      # 2차·3차


def chain_user(q, analysis: str) -> str:
    return f"{_user(q)}\n\n{CHAIN_INSTRUCTION}\n\n<analysis_so_far>\n{analysis}\n</analysis_so_far>"


def fit_analysis(parts: list[str], fixed_chars: int) -> tuple[str, bool]:
    """parts를 이어 붙이고, (고정 부분 + 분석)이 MAX_INPUT_TOKENS를 넘을 것 같으면 분석의 앞부분을 잘라 낸다."""
    text = "\n\n".join(p for p in parts if p and p.strip())
    budget = int(MAX_INPUT_TOKENS * CHARS_PER_TOKEN) - fixed_chars - len(TRIM_MARK)
    if len(text) <= budget:
        return text, False
    return TRIM_MARK + text[-max(budget, 0):], True


class GenHybridChain(GenHybridCont):
    name = "gen_hybrid_chain"
    chain_params = dict(GenHybridCont.reason_params)          # low, 4096, temp 0 (1차와 같음)

    def describe(self) -> dict:
        return {**super().describe(), "chain_params": self.chain_params, "n_chain": N_CHAIN,
                "max_input_tokens": MAX_INPUT_TOKENS, "chars_per_token": CHARS_PER_TOKEN}

    def solve_general(self, q, llm) -> Prediction:
        info = {"answer_call": None, "solve_route": "none", "call_tags": [], "call_finish_reasons": [],
                "call_reasoning_chars": [], "trimmed_calls": [], "reason_finish_reason": None,
                "reasoning_chars": None, "votes": [], "used_plain": False}
        parts: list[str] = []                # 지금까지의 reasoning (호출 순서대로)
        sys_reason = SYSTEM_GENERAL + BRIEF_THINKING

        def call(messages, tag, params):
            out = llm.chat(messages, tag=tag, **params)
            reasoning = getattr(llm, "last_reasoning", None)
            info["call_tags"].append(tag)
            info["call_finish_reasons"].append(getattr(llm, "last_finish_reason", None))
            info["call_reasoning_chars"].append(None if reasoning is None else len(reasoning))
            letter, _ = extract_letter(out, q.letters)
            return out, reasoning, letter

        def done(letter, out, route):
            info.update(answer_call=len(info["call_tags"]), solve_route=route, votes=[letter],
                        used_plain=route == "plain")
            return Prediction(letter, out, "single", info=info)

        def keep(reasoning, out):            # 답 없이 끝난 호출의 생각을 쌓는다
            parts.append(reasoning or "")
            if out and out.strip():
                parts.append(out)

        # 1차
        out, reasoning, letter = call([{"role": "system", "content": sys_reason},
                                       {"role": "user", "content": _user(q)}], "reason1", self.reason_params)
        info.update(reason_finish_reason=info["call_finish_reasons"][0],
                    reasoning_chars=info["call_reasoning_chars"][0])
        if letter:
            return done(letter, out, "reason")
        keep(reasoning, out)
        has_reasoning = bool(reasoning and reasoning.strip())

        # 2·3차: 추론을 켠 채 이어 생각하기
        if has_reasoning:
            for k in range(2, 2 + N_CHAIN):
                if llm.remaining <= 0:
                    break
                fixed = len(sys_reason) + len(chain_user(q, ""))
                analysis, trimmed = fit_analysis(parts, fixed)
                if trimmed:
                    info["trimmed_calls"].append(len(info["call_tags"]) + 1)
                out, reasoning, letter = call([{"role": "system", "content": sys_reason},
                                               {"role": "user", "content": chain_user(q, analysis)}],
                                              f"chain{k}", self.chain_params)
                if letter:
                    return done(letter, out, f"chain{k}")
                keep(reasoning, out)

            # 4차: gen_hybrid_cont의 2차와 같은 방식 (추론 끔)
            if llm.remaining > 0:
                fixed = len(SYSTEM_GENERAL) + len(cont_user(q, ""))
                analysis, trimmed = fit_analysis(parts, fixed)
                if trimmed:
                    info["trimmed_calls"].append(len(info["call_tags"]) + 1)
                out, _, letter = call([{"role": "system", "content": SYSTEM_GENERAL},
                                       {"role": "user", "content": cont_user(q, analysis)}], "cont", self.cont_params)
                if letter:
                    return done(letter, out, "cont")

        # 5차: plain retry
        if llm.remaining > 0:
            info["used_plain"] = True
            out, _, letter = call([{"role": "system", "content": SYSTEM_GENERAL},
                                   {"role": "user", "content": _user(q)}], "plain", self.plain_params)
            if letter:
                return done(letter, out, "plain")
        return Prediction(None, out, "none", info=info)
