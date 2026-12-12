"""결정표를 '두 분석 비교(토론)'로 바꾸기 (12/04, 아영). 태희 ys.py 위에 얹는다. ys.py는 고치지 않는다.

교수님이 예로 드신 '에이전트끼리 토론 / 검증하는 모델 넣기'와 '호출 배분 바꾸기'를 합친 변형.

발견 (fresh 420, ys_sc_perm_fx 로그):
  두 표가 갈리고 둘 다 잘려 강제 답변까지 쓴 문항이 81개(정확도 34.6%).
  이때 호출이 4번 쓰여 세 번째 표는 마지막 1번뿐 → low로 풀다 또 잘려 대부분 버려짐(None) → 1번째 표로 감.
  그런데 이 시점에는 '1·2번째 풀이의 잘린 추론 전체'라는 정보가 이미 있다. 새로 푸는 대신 그것을 쓴다.

변경: 세 번째 표를 낼 때 남은 호출이 1번뿐이고 1·2번째 풀이가 둘 다 잘렸으면,
      새로 풀지 않고 두 풀이의 (잘린) 추론과 각자의 결론을 한 번에 보여 주고
      "두 분석이 갈리는 지점을 찾아 어느 쪽이 맞는지 판정하라"를 reasoning none으로 1번 묻는다.
      그 답이 세 번째 표가 된다 (2:1로 결정되거나, 제3의 보기면 기존 규칙대로).
그 외(학칙, 일치한 문항, 호출 여유가 있는 세 번째 표)는 ys_sc_perm_fx와 완전히 같다.
보기 순서를 바꾼 풀이의 추론은 글자가 다르므로, 결론은 '보기 내용'으로 보여 주고 글자는 지금 보여 주는 순서로 고르게 한다.
"""
from __future__ import annotations

import re

from ..answer import extract_letter
from .ys import FORCE, GEN, YS_VARIANTS, letters_line

_BASE = next(c for c in YS_VARIANTS if c.name == "ys_sc_perm_fx")
_OPT_RE = re.compile(r"^\(([A-J])\)\s*(.*)$", re.M)

DEBATE = (
    "\n\n---\n"
    "Two earlier attempts at this question disagree. Both were cut off before finishing; their reasoning is below. "
    "The attempts may have seen the options in a different order, so their option letters do not match the letters above: "
    "rely on the option TEXT.\n"
    "<attempt_1 concluded=\"{c1}\">\n{r1}\n</attempt_1>\n"
    "<attempt_2 concluded=\"{c2}\">\n{r2}\n</attempt_2>\n"
    "Task: Find the exact point where the two attempts diverge. Check that point against the question's wording and "
    "the established rule, definition or fact, and decide which conclusion is correct. Choose a different option only "
    "if both are clearly wrong. Explain briefly, then end with the required [ANSWER]: (X) line, where X is a letter "
    "as the options are shown above.\n\n{letters}"
)


def _opt_text(user: str, letter: str | None) -> str:
    if not letter:
        return "no answer"
    for l, t in _OPT_RE.findall(user):
        if l == letter:
            return t.strip()
    return f"({letter})"


class YSScPermFxDebate(_BASE):
    name = "ys_sc_perm_fx_debate"

    def _solve(self, llm, q, system, user, effort, temperature, tag):
        mem = getattr(llm, "_ys_mem", None)
        if mem is None:
            mem = {}
            setattr(llm, "_ys_mem", mem)

        if tag == "answer2" and llm.remaining <= 1 and all(mem.get(t, {}).get("cut") for t in ("answer0", "answer1")):
            a, b = mem["answer0"], mem["answer1"]
            content = user + DEBATE.format(c1=a["text"], r1=a["reasoning"] or "(none)", c2=b["text"],
                                           r2=b["reasoning"] or "(none)", letters=letters_line(q))
            out = llm.chat([{"role": "system", "content": system}, {"role": "user", "content": content}],
                           tag="answer2_debate", reasoning_effort="none", **GEN)
            letter, method = extract_letter(out, q.letters)
            return (letter if letter in q.letters else None), out, "debate_" + method, False

        # 1·2번째 풀이: 기존 _solve와 같은 동작. 첫 호출의 추론과 잘림 여부, 결론 내용을 기억해 둔다.
        msgs = [{"role": "system", "content": system}, {"role": "user", "content": user}]
        out = llm.chat(msgs, tag=tag, reasoning_effort=effort, **dict(GEN, temperature=temperature))
        rec = llm.last
        letter, method = extract_letter(out, q.letters)
        if letter in q.letters:
            mem[tag] = {"cut": False}
            return letter, out, method, False
        cut = rec is not None and rec.finish_reason == "length"
        if rec is None or llm.remaining <= 0 or (rec.finish_reason != "length" and not self.cfg.get("force_stop")):
            mem[tag] = {"cut": False}
            return None, out, "none", False
        pr = f"<previous_visible_response>\n{out}\n</previous_visible_response>\n" if (out or "").strip() else ""
        m2 = [msgs[0], {"role": "user", "content": user + FORCE.format(
            prev=rec.reasoning or "(none — the previous call returned no reasoning)", prev_resp=pr, letters=letters_line(q))}]
        o2 = llm.chat(m2, tag=tag + "_force", reasoning_effort="none", **GEN)
        l2, m2_ = extract_letter(o2, q.letters)
        l2 = l2 if l2 in q.letters else None
        mem[tag] = {"cut": cut, "reasoning": rec.reasoning, "text": _opt_text(user, l2)}
        return l2, (out or "") + "\n--- force ---\n" + (o2 or ""), "force_" + m2_, True


DEBATE_VARIANTS = [YSScPermFxDebate]
