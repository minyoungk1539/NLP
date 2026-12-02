"""final_ext_qgen: final_ext의 전문지식 경로에 검색어 생성 호출 1번을 더한 판 (윤서 2-C-1 Raw-none 질의 생성).

전문지식 문항 (최대 4회 호출, 타임아웃 재시도 포함)
  0차 qgen   : 윤서 브랜치 experiments/dev-v1-114/reference_code/scripts/raw_preretrieval.py의 Raw 프롬프트 그대로.
               RAW_PROMPT + FORMAT_NOTE, user 메시지 1개, system 없음, temperature 0, max_tokens 4096, reasoning_effort none
               (= 윤서 GEN = config.DEFAULT_GEN_PARAMS, EFFORTS 중 'none').
               응답 파싱도 윤서의 parse() 그대로 (**·__ 제거, 네 항목 제목을 정규식으로 찾고, 검색어 값의 첫 줄).
               분석이 length로 끝났거나, 검색어를 못 찾았거나, API 오류(재시도 후에도)면 Q1(= q.render())로 대체.
  검색      : 검색어를 solar-embedding-2-query로 임베딩해 index/ext_v1에서 Top-5 (Q1 대체 시 라우팅 때 임베딩 캐시 재사용).
               분석의 다른 항목(필요한 정보·분야·추천 방식)은 풀이에 넣지 않는다 (윤서와 같음).
  1–3차     : final_ext와 같은 reason → cont → plain (FinalExt.solve_general을 그대로 부르고 검색 결과만 바꾼다).
학칙 문항: final과 같다 (호출 한도만 세션 기본 5회).

타임아웃 재시도
  - 모든 LLM 호출(학칙 경로 포함)을 _RetryLLM으로 감싼다. openai.APITimeoutError가 나면 같은 호출을 한 번 더 보낸다.
    재시도도 호출 1회로 센다 (QuestionSession이 실패한 호출도 센다). 전문지식 문항은 재시도를 합쳐 4회를 넘지 않는다.
  - 재시도까지 실패하거나 한도가 남지 않으면 그 호출은 빈 응답("")으로 처리하고 다음 단계로 간다
    (qgen → Q1 대체, reason1 → plain, 학칙 투표 → 그 표만 무효).
기록 (폴백 답을 정확도에서 뺄 수 있게)
  pred.info["api_timeouts"]    [{"tag", "attempt", "error"}] 타임아웃이 난 호출들
  pred.info["api_failed_calls"] 재시도 후에도 실패했거나 한도가 없어 보내지 못한 호출 tag
  pred.info["answer_from_model"] 모델 응답에서 답을 뽑았으면 True. False면 results의 pred는 run.py의 폴백 글자다.
  pred.info["fallback_cause"]  None / "api_failure" (실패한 호출이 있었고 답 없음) / "no_answer" (응답은 다 받았는데 답 없음)
  pred.info["qgen"]            {query, query_used, fallback, finish_reason, field, method}
  → scripts/score_without_fallback.py <run_dir> 로 폴백 문항을 뺀 정확도를 본다.
"""
from __future__ import annotations

import re
import threading

import openai

from ..embeddings import MockEmbedder
from .base import Prediction
from .final_ext import FinalExt

# ── 윤서 raw_preretrieval.py에서 그대로 옮긴 부분 (문구·정규식 변경 없음) ─────────────────
RAW_PROMPT = """Analyze the question and determine what information should be retrieved to answer it.

Return the following:
- Information needed
- Search query
- Relevant academic field
- Recommended retrieval method (Dense or BM25)

Question:
{question_with_choices}"""
FORMAT_NOTE = """

Use exactly this output format (one search query only):
Information needed: <text>
Search query: <text>
Relevant academic field: <text>
Recommended retrieval method: <Dense or BM25>"""

FIELD_RE = {"info": r"information needed", "query": r"search query", "field": r"relevant academic field", "method": r"recommended retrieval method"}


def analysis_messages(q):
    return [{"role": "user", "content": RAW_PROMPT.format(question_with_choices=q.render()) + FORMAT_NOTE}]


def parse(text: str | None) -> dict:
    out = {k: None for k in FIELD_RE}
    out["method_norm"] = None
    if not text:
        return out
    t = text.replace("**", "").replace("__", "")
    heads = []
    for k, p in FIELD_RE.items():
        m = re.search(rf"(?im)^[\s\-#>*\d.]*{p}\s*(?:\([^)]*\))?\s*[:：]\s*", t)
        if m:
            heads.append((m.start(), m.end(), k))
    heads.sort()
    for i, (s, e, k) in enumerate(heads):
        end = heads[i + 1][0] if i + 1 < len(heads) else len(t)
        out[k] = t[e:end].strip().strip('"').strip() or None
    if out["method"]:
        mm = out["method"].lower()
        out["method_norm"] = "Dense" if "dense" in mm and "bm25" not in mm else ("BM25" if "bm25" in mm and "dense" not in mm else "UNCLEAR")
    else:
        out["method_norm"] = None
    if out["query"]:
        out["query"] = out["query"].splitlines()[0].strip().strip('"').strip("`").strip()
    return out
# ── 옮긴 부분 끝 ─────────────────────────────────────────────────────────────────


GENERAL_MAX_CALLS = 4


class _RetryLLM:
    """QuestionSession 감싸개: 타임아웃이면 한 번 재시도, 호출 상한(cap)을 따로 둔다."""

    def __init__(self, llm, cap: int):
        self._llm, self.cap = llm, cap
        self.timeouts: list[dict] = []
        self.failed: list[str] = []
        self._failed_last = False

    @property
    def calls_used(self) -> int:
        return self._llm.calls_used

    @property
    def remaining(self) -> int:
        return max(0, min(self._llm.remaining, self.cap - self._llm.calls_used))

    @property
    def last_reasoning(self):
        return None if self._failed_last else getattr(self._llm, "last_reasoning", None)

    @property
    def last_finish_reason(self):
        return "api_failure" if self._failed_last else getattr(self._llm, "last_finish_reason", None)

    def chat(self, messages, tag: str = "answer", **params) -> str:
        self._failed_last = False
        for attempt in (1, 2):
            if self.remaining <= 0:
                break
            try:
                return self._llm.chat(messages, tag=tag if attempt == 1 else f"{tag}_retry_timeout", **params)
            except openai.APITimeoutError as e:
                self.timeouts.append({"tag": tag, "attempt": attempt, "error": f"{type(e).__name__}: {e}"})
        self.failed.append(tag)
        self._failed_last = True
        return ""


class FinalExtQgen(FinalExt):
    name = "final_ext_qgen"
    qgen_params = {"temperature": 0.0, "max_tokens": 4096, "reasoning_effort": "none"}
    general_max_calls = GENERAL_MAX_CALLS

    def setup(self) -> None:
        super().setup()
        self._tls = threading.local()       # 문항별 검색어 (run.py가 여러 스레드로 같은 파이프라인을 쓴다)

    def describe(self) -> dict:
        return {**super().describe(), "ext_query": "Raw-none query generation (윤서 2-C-1), Q1 fallback",
                "qgen_params": self.qgen_params, "general_max_calls": self.general_max_calls,
                "qgen_prompt": RAW_PROMPT + FORMAT_NOTE, "timeout_retry": 1}

    # 학칙·전문지식 모두 감싼 세션으로 푼다 (학칙 경로 코드는 final 그대로)
    def predict(self, q, llm) -> Prediction:
        rl = _RetryLLM(llm, cap=llm.max_calls if hasattr(llm, "max_calls") else 5)
        pred = super().predict(q, rl)
        answered = pred.letter in q.letters
        pred.info.update(api_timeouts=rl.timeouts, api_failed_calls=rl.failed, answer_from_model=answered,
                         fallback_cause=None if answered else ("api_failure" if rl.failed else "no_answer"))
        return pred

    def ext_search(self, q):
        query = getattr(self._tls, "query", None)
        if not query:                                       # Q1 대체: 라우팅 때와 같은 문자열 → 임베딩 캐시
            return super().ext_search(q)
        qvec = self.ext_embedder.embed_queries([query])[0]
        return self.ext_index.search(qvec, self.ext_top_k)

    def solve_general(self, q, llm) -> Prediction:
        if isinstance(llm, _RetryLLM):
            llm.cap = min(llm.cap, self.general_max_calls)
        out = llm.chat(analysis_messages(q), tag="qgen", **self.qgen_params)
        finish = getattr(llm, "last_finish_reason", None)
        p = parse(out)
        fb = ""
        if finish == "api_failure":
            fb = "api_error"
        elif finish == "length":
            fb = "length"
        elif not p["query"]:
            fb = "no_query"
        self._tls.query = None if fb else p["query"]
        try:
            pred = super().solve_general(q, llm)
        finally:
            self._tls.query = None
        pred.info["qgen"] = {"query": p["query"], "query_used": q.render() if fb else p["query"], "fallback": fb,
                             "finish_reason": finish, "field": p["field"], "method": p["method_norm"]}
        return pred
