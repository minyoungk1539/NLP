"""final_v2: final에서 전문지식(MMLU) 경로의 cont 단계만 '같은 cont 3번 + 다수결'로 바꾼 판.

근거 (scratchpad rep_out.json, 2026-12-01): law100·holdout에서 잘린 문항 30개의 기존 cont 입력을 그대로 3번씩 다시 보냈더니
  temperature 0인데도 9/30 문항(30%)에서 답이 갈렸다 (3회 쌍별 불일치 18/90 = 20.0%).

학칙 문항: final과 완전히 같다 (Final.predict 그대로, 3회 다수결·여러 글자 답 무효).
전문지식 문항 (최대 4회 = 첫 호출 + cont 3회, 모든 호출 max_tokens 4096)
  1차 reason : final과 같다 (SYSTEM_GENERAL + BRIEF_THINKING, low, 4096, temp 0). 답이 나오면 끝.
  2–4차 cont : 답이 없고 reasoning 텍스트가 있으면, final과 같은 cont 메시지(같은 시스템 프롬프트·CONT_INSTRUCTION·
               <interrupted_analysis>·cont_params)를 그대로 최대 3번 보낸다.
               다수결로 정하고, 동률이면 먼저 나온 답. 답을 못 뽑은 표는 버린다.
               처음 두 표가 같은 글자면 셋째 표와 관계없이 결과가 정해지므로 셋째 호출은 보내지 않는다
               (cont_early_stop=True, 결과는 3번 다 보낼 때와 같다).
  plain      : reasoning 텍스트가 없을 때, 또는 cont 표가 하나도 없고 호출이 남았을 때만 final과 같은 plain 1회.
기록: pred.info["cont_votes"] (cont 각 호출의 답, 못 뽑으면 None), ["cont_calls"], ["cont_early_stop"]
      + final과 같은 solve_route / reason_finish_reason / reasoning_chars / votes / used_plain
"""
from __future__ import annotations

from collections import Counter

from ..answer import extract_letter
from .base import Prediction
from .final import Final
from .gen_hybrid_cont import cont_user
from .mmlu_exp import BRIEF_THINKING, SYSTEM_GENERAL, _user

GENERAL_MAX_CALLS = 4
CONT_N_VOTES = 3


class FinalV2(Final):
    name = "final_v2"
    cont_n_votes = CONT_N_VOTES
    cont_early_stop = True
    general_max_calls = GENERAL_MAX_CALLS

    def describe(self) -> dict:
        return {**super().describe(), "general_solver": "gen_hybrid_cont + cont 3-vote",
                "cont_n_votes": self.cont_n_votes, "cont_early_stop": self.cont_early_stop,
                "general_max_calls": self.general_max_calls}

    def solve_general(self, q, llm) -> Prediction:
        start = llm.calls_used
        left = lambda: min(llm.remaining, self.general_max_calls - (llm.calls_used - start))
        info = {"solve_route": "none", "reason_finish_reason": None, "reasoning_chars": None,
                "votes": [], "used_plain": False, "cont_votes": [], "cont_calls": 0, "cont_early_stop": False}

        # 1차: final과 같은 추론 호출
        out = llm.chat([{"role": "system", "content": SYSTEM_GENERAL + BRIEF_THINKING},
                        {"role": "user", "content": _user(q)}], tag="reason1", **self.reason_params)
        reasoning = getattr(llm, "last_reasoning", None)
        finish = getattr(llm, "last_finish_reason", None)
        info.update(reason_finish_reason=finish, reasoning_chars=None if reasoning is None else len(reasoning))
        letter, _ = extract_letter(out, q.letters)
        if letter:
            info.update(solve_route="reason", votes=[letter])
            return Prediction(letter, out, "single", info=info)

        # 2–4차: 같은 cont 메시지를 최대 3번, 다수결
        if reasoning and reasoning.strip():
            msgs = [{"role": "system", "content": SYSTEM_GENERAL}, {"role": "user", "content": cont_user(q, reasoning)}]
            outs, votes = [], []
            for i in range(self.cont_n_votes):
                if left() <= 0:
                    break
                o = llm.chat(msgs, tag=f"cont{i + 1}", **self.cont_params)
                outs.append(o)
                votes.append(extract_letter(o, q.letters)[0])
                if self.cont_early_stop and len(votes) == 2 and votes[0] and votes[0] == votes[1]:
                    info["cont_early_stop"] = True
                    break
            info.update(cont_votes=votes, cont_calls=len(votes))
            valid = [v for v in votes if v]
            if valid:
                counts = Counter(valid)
                top = max(counts.values())
                winner = next(v for v in valid if counts[v] == top)          # 동률이면 먼저 나온 답
                info.update(solve_route="cont", votes=valid)
                return Prediction(winner, outs[votes.index(winner)], "cont_vote", info=info)
            out = outs[-1] if outs else out

        # plain: reasoning이 없었거나 cont 표가 하나도 없을 때
        if left() > 0:
            info["used_plain"] = True
            out = llm.chat([{"role": "system", "content": SYSTEM_GENERAL}, {"role": "user", "content": _user(q)}],
                           tag="plain", **self.plain_params)
            letter, _ = extract_letter(out, q.letters)
            if letter:
                info.update(solve_route="plain", votes=[letter])
                return Prediction(letter, out, "single", info=info)
        return Prediction(None, out, "none", info=info)
