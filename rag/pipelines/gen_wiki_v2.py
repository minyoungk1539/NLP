"""gen_wiki_v2: gen_wiki_q(LLM이 검색어를 만드는 위키백과 RAG) 수정판.

gen_wiki_q(runs/20261128-135320_gen_wiki_q_mmlu88_wikiq_1)는 52/88로 gen_prompt(57, 57)보다 낮았다.
검색어 호출에서 LLM이 문제를 먼저 풀어 버려 보기 글자("(J)", "F"), 계산식("d1 = … = 0.6806"),
답 문장("(E) Yes, but only if …")이 검색어로 나갔고, 무관한 문서(J. J. Abrams, Vitamin D …)가 82문항 중 36개에 붙었다.
무관 구절이 붙은 36문항에서 20개를 맞혀 gen_prompt 평균 25.0개보다 낮았다.

gen_wiki_q 대비 바뀐 점
  ① 검색어 프롬프트: 문제를 풀지 말고 보기 글자·답·계산식 없이, 개념·이론·인물·사건 이름만 1–3개, 각 5단어 이내
  ② 검색어 검증: 보기 글자뿐인 것, '='이 있는 것, 숫자 비율이 높은 것, 60자를 넘는 것은 버린다.
     남는 검색어가 없으면 구절 없이 푼다 (gen_wiki_q는 이때 질문 앞 300자로 검색했다)
  ③ 계산형 문제(질문에 숫자·$·%가 많거나 보기가 대부분 숫자)는 검색어 호출 없이 바로 구절 없이 푼다 (LLM 1회)
  ④ 가져온 구절마다 질문과의 임베딩 코사인 유사도를 계산해 기준값 미만은 버린다 (기본 0.35)
     질문은 query 모델, 구절("제목\\n본문")은 passage 모델로 임베딩한다 (학칙 검색과 같은 방식)
  ⑤ 답변 시스템 프롬프트: 구절이 질문과 직접 관련 없으면 무시하고 자기 지식으로 풀라는 지시
     구절이 하나도 안 남으면 gen_prompt와 같은 SYSTEM_GENERAL·같은 사용자 메시지로 푼다
  ⑥ 제목 필터: 제목에 (disambiguation) (musician) (band) (film) (album) (apparel) (name)이 있는 구절은 버린다.
     괄호 안에 수식어가 더 붙은 경우("Thor (2011 film)", "Bonobo (British musician)")도 버린다.
     gen_wiki_q 예: Equivocation (disambiguation), Bonobos (apparel), Bonobo (musician), Lincoln (film)
     "List of …" 문서는 버리지 않는다 (List of fallacies, List of chemical analysis methods처럼 관련 있는 경우가 있음).
  ⑦ 남은 구절 중 유사도 상위 N개만 넣는다 (기본 3). 프롬프트에는 유사도 높은 순으로 넣는다.
학칙 경로와 답 추출 방식은 gen_wiki_q와 같다 (재시도 없음). LLM 호출: 계산형 1회, 그 외 2회.

기준값 바꾸기 (run.py는 공용 파일이라 인자를 추가하지 않았다)
  환경변수 WIKI_MIN_SIM, 또는 args.wiki_min_sim 속성이 있으면 그 값을 쓴다.
    PowerShell:  $env:WIKI_MIN_SIM = "0.30"; .venv\\Scripts\\python.exe run.py --pipeline gen_wiki_v2 ...
    Git Bash:    WIKI_MIN_SIM=0.30 .venv/Scripts/python.exe run.py --pipeline gen_wiki_v2 ...
  상위 N개: 환경변수 WIKI_TOP_N 또는 args.wiki_top_n (기본 3, 0이면 제한 없음)
  실제로 쓴 값은 config.json의 pipeline.wiki_min_sim·wiki_top_n과 pred.info에 남는다.

기록 (pred.info)
  wiki_skip          : 구절 없이 푼 이유 (calc / no_valid_query / no_search_results / all_title_filtered /
                       all_below_threshold), 붙었으면 None
  calc_check         : 계산형 판정에 쓴 수치
  wiki_queries_raw   : 검색어 호출의 원래 출력 줄
  wiki_queries       : 검증을 통과해 실제로 검색한 검색어
  wiki_queries_dropped: [{"query", "reason"}]
  wiki_passages      : 가져온 구절마다 {"title", "sim", "kept", "drop"} (버린 구절도 유사도를 기록)
                       drop: None(넣음) / "title"(제목 필터) / "below_threshold" / "top_n"(상위 N개 밖)
  wiki_titles        : 실제로 프롬프트에 넣은 구절 제목
"""
from __future__ import annotations

import os
import re

import numpy as np

from ..answer import extract_letter
from .base import Prediction
from .mmlu_exp import SYSTEM_GENERAL, GenWikiQuery, _user

DEFAULT_MIN_SIM = 0.35
DEFAULT_TOP_N = 3
MAX_QUERY_CHARS = 60
MAX_QUERY_DIGIT_RATIO = 0.3

SYSTEM_QUERY_V2 = (
    "You write search queries for English Wikipedia. Do NOT solve the question. "
    "Do not write option letters, the answer, or any calculation or formula. "
    "Write only the names of the concepts, theories, doctrines, people or events needed to solve it: "
    "1 to 3 queries, each at most 5 words, one per line, with no numbering, quotes or other text."
)

SYSTEM_GENERAL_CONTEXT_V2 = (
    SYSTEM_GENERAL
    + "\nYou are also given encyclopedia excerpts that were retrieved automatically. If an excerpt is not "
    "directly relevant to the question, ignore it completely and solve the question with your own knowledge; "
    "do not let an unrelated excerpt change your answer."
)

# ② 검색어 검증
_LETTERS_ONLY_RE = re.compile(r"^(?:[\s(\[]*[A-Ja-j][\s)\].,:]*)+$")     # "(J)", "F", "G I", "(A) (B) (C)"
_LIST_PREFIX_RE = re.compile(r"^\s*(?:[-*•]|\d+[.)])\s+")               # "1. …", "- …" (형식 정리만)


# ⑥ 제목 필터: 동음이의 문서·대중문화·이름·목록 문서
_BAD_TITLE_RE = re.compile(
    r"\([^()]*\b(?:disambiguation|musician|band|film|album|apparel|name)\)", re.IGNORECASE)


def bad_title(title: str) -> bool:
    return bool(_BAD_TITLE_RE.search(title or ""))


def check_query(query: str) -> str | None:
    """버릴 이유를 돌려준다. 통과하면 None."""
    if not query:
        return "empty"
    if _LETTERS_ONLY_RE.match(query):
        return "option_letters"
    if "=" in query:
        return "equals"
    chars = [c for c in query if not c.isspace()]
    if chars and sum(c.isdigit() for c in chars) / len(chars) > MAX_QUERY_DIGIT_RATIO:
        return "digit_ratio"
    if len(query) > MAX_QUERY_CHARS:
        return "too_long"
    return None


# ③ 계산형 판정
_NUM_RE = re.compile(r"\d+(?:[.,]\d+)*")
_YEAR_RE = re.compile(r"^(1[0-9]{3}|20[0-9]{2})$")


def _numeric_option(text: str) -> bool:
    chars = [c for c in text if not c.isspace()]
    return bool(chars) and sum(c.isdigit() for c in chars) / len(chars) >= 0.4


def calc_check(q) -> tuple[bool, dict]:
    """(계산형인가, 판정 수치).

    질문에 숫자가 2개 이상 + $·%가 1개 이상 있고, 보기의 30% 이상에 숫자가 있으면 계산형.
    - 보기 조건: 법 사례 문항도 질문에 금액이 나온다 (dev_mmlu88 M-LAW-01451 "$500,000", M-LAW-01323). 보기는 글이다.
    - $·% 조건: 역사 문항은 보기에 숫자가 있어도("about 10,500 years ago") 질문에 $·%가 없다.
    연도처럼 보이는 네 자리 수(1000–2099)는 숫자 개수에서 뺀다.
    dev_mmlu88에서는 경영 계산 문항 13개와 S-022, 모두 14개가 걸린다 (M-PSY-02684 분포 문항은 $·%가 없어 안 걸림).
    """
    nums = [n for n in _NUM_RE.findall(q.stem) if not _YEAR_RE.match(n)]
    money_pct = q.stem.count("$") + q.stem.count("%")
    opts = list(q.options.values())
    digit_opts = sum(bool(re.search(r"\d", o)) for o in opts) / len(opts) if opts else 0.0
    numeric_opts = sum(_numeric_option(o) for o in opts) / len(opts) if opts else 0.0
    is_calc = len(nums) >= 2 and money_pct >= 1 and digit_opts >= 0.3
    return is_calc, {"numbers": len(nums), "money_pct": money_pct, "options_with_digits": round(digit_opts, 2),
                     "numeric_options": round(numeric_opts, 2)}


class GenWikiV2(GenWikiQuery):
    name = "gen_wiki_v2"

    def setup(self) -> None:
        super().setup()
        val = getattr(self.args, "wiki_min_sim", None)
        if val is None:
            val = os.environ.get("WIKI_MIN_SIM")
        self.min_sim = float(val) if val not in (None, "") else DEFAULT_MIN_SIM
        val = getattr(self.args, "wiki_top_n", None)
        if val is None:
            val = os.environ.get("WIKI_TOP_N")
        self.top_n = int(val) if val not in (None, "") else DEFAULT_TOP_N

    def describe(self) -> dict:
        return {**super().describe(), "wiki_min_sim": self.min_sim, "wiki_top_n": self.top_n,
                "max_query_chars": MAX_QUERY_CHARS,
                "max_query_digit_ratio": MAX_QUERY_DIGIT_RATIO}

    def queries_v2(self, q, llm) -> tuple[list[str], list[str], list[dict]]:
        out = llm.chat([{"role": "system", "content": SYSTEM_QUERY_V2}, {"role": "user", "content": q.render()}],
                       tag="query", max_tokens=200)
        raw = [ln.strip() for ln in (out or "").splitlines() if ln.strip()]
        kept, dropped = [], []
        for ln in raw:
            query = _LIST_PREFIX_RE.sub("", ln).strip(" -*\"'`")
            reason = check_query(query)
            if reason:
                dropped.append({"query": query, "reason": reason})
            elif query not in kept:
                kept.append(query)
        return raw, kept[:3], dropped

    def filter_passages(self, q, passages: list[dict]) -> list[dict]:
        """모든 구절에 유사도와 drop 이유를 붙인다. 넣을 구절은 kept=True (남은 것 중 유사도 상위 N개).
        제목 필터에 걸린 구절도 유사도는 계산해 둔다 (분포 분석용)."""
        if not passages:
            return []
        qvec = self.embedder.embed_queries([q.render()])[0]     # 라우팅 검색 때 캐시된 벡터
        pvecs = self.embedder.embed_passages([f"{p['title']}\n{p['text']}" for p in passages])
        sims = np.asarray(pvecs) @ np.asarray(qvec)
        scored = []
        for p, s in zip(passages, sims):
            s = round(float(s), 4)
            drop = "title" if bad_title(p["title"]) else ("below_threshold" if s < self.min_sim else None)
            scored.append({**p, "sim": s, "drop": drop})
        ok = sorted((p for p in scored if p["drop"] is None), key=lambda p: -p["sim"])
        if self.top_n > 0:
            for p in ok[self.top_n:]:
                p["drop"] = "top_n"
        for p in scored:
            p["kept"] = p["drop"] is None
        return scored

    def solve_general(self, q, llm) -> Prediction:
        is_calc, calc_info = calc_check(q)
        info = {"wiki_min_sim": self.min_sim, "wiki_top_n": self.top_n, "calc_check": calc_info, "wiki_skip": None,
                "wiki_queries_raw": [], "wiki_queries": [], "wiki_queries_dropped": [],
                "wiki_passages": [], "wiki_titles": []}
        kept: list[dict] = []
        if is_calc:
            info["wiki_skip"] = "calc"
        else:
            raw, queries, dropped = self.queries_v2(q, llm)
            info.update(wiki_queries_raw=raw, wiki_queries=queries, wiki_queries_dropped=dropped)
            if not queries:
                info["wiki_skip"] = "no_valid_query"
            else:
                scored = self.filter_passages(q, self.wiki.passages(queries, n_pages=self.n_pages))
                info["wiki_passages"] = [{"title": p["title"], "sim": p["sim"], "kept": p["kept"], "drop": p["drop"]}
                                         for p in scored]
                kept = sorted((p for p in scored if p["kept"]), key=lambda p: -p["sim"])
                if not scored:
                    info["wiki_skip"] = "no_search_results"
                elif not kept:
                    info["wiki_skip"] = ("all_title_filtered" if all(p["drop"] == "title" for p in scored)
                                         else "all_below_threshold")
        info["wiki_titles"] = [p["title"] for p in kept]

        if kept:
            context = "\n\n".join(f"[{i + 1}] {p['title']}\n{p['text']}" for i, p in enumerate(kept))
            messages = [{"role": "system", "content": SYSTEM_GENERAL_CONTEXT_V2},
                        {"role": "user", "content": _user(q, context)}]
        else:                                                   # gen_prompt와 같은 요청
            messages = [{"role": "system", "content": self.system}, {"role": "user", "content": _user(q)}]
        out = llm.chat(messages, tag="general", **self.gen_params)
        letter, method = extract_letter(out, q.letters)
        return Prediction(letter, out, method, info=info)
