"""LLM 호출 래퍼.

- 모델은 config.CHAT_MODEL(solar-mini4-260922)로 고정. 다른 모델을 넘기면 에러.
- 문항마다 QuestionSession을 하나 만들고, 그 세션으로만 호출한다.
  세션이 호출 수를 세고 5회를 넘기려 하면 BudgetExceeded를 던진다.
  (보수적으로 집계: API 오류로 실패한 호출도 1회로 센다.)
- max_tokens ≤ 4096 강제, n>1 금지 (한 번에 여러 샘플 = 여러 호출로 볼 소지가 있음).
- 모든 호출은 CallRecord로 남아 runs/<run>/calls.jsonl에 저장된다.
"""
from __future__ import annotations

import hashlib
import re
import threading
import time
from dataclasses import asdict, dataclass

from . import config


class BudgetExceeded(RuntimeError):
    pass


@dataclass
class CallRecord:
    question_id: str
    call_index: int
    tag: str
    params: dict
    messages: list
    output: str | None
    usage: dict | None
    latency_s: float
    error: str | None = None
    reasoning: str | None = None          # 모델의 숨은 추론 텍스트 (응답의 message.reasoning)
    finish_reason: str | None = None      # 'length'면 max_tokens에서 잘림

    def to_dict(self) -> dict:
        return asdict(self)


class RateLimiter:
    """요청 시작 간격을 60/rpm초 이상으로 유지 (스레드 공유)."""

    def __init__(self, rpm: float):
        self.interval = 60.0 / rpm if rpm else 0.0
        self._lock = threading.Lock()
        self._next = 0.0

    def wait(self) -> None:
        if not self.interval:
            return
        with self._lock:
            now = time.monotonic()
            start = max(now, self._next)
            self._next = start + self.interval
        if start > now:
            time.sleep(start - now)


class UpstageChat:
    """실제 Upstage 호출 백엔드. 여러 스레드에서 같이 써도 된다."""

    def __init__(self, api_key: str | None = None, timeout: float = 120, max_retries: int = 5):
        from openai import OpenAI

        self.client = OpenAI(
            api_key=api_key or config.get_api_key(),
            base_url=config.BASE_URL,
            timeout=timeout,
            max_retries=max_retries,            # 429·5xx·연결 오류는 SDK가 지수 백오프로 재시도
        )
        self._drop_reasoning = False
        self._lock = threading.Lock()
        self._limiter = RateLimiter(config.CHAT_RPM)

    def _create(self, messages, params):
        """분당 요청 한도(키당 100회)를 넘지 않게 간격을 두고, 429가 나면 기다렸다가 다시 보낸다.
        429로 거절된 요청은 모델이 실행되지 않았으므로 문항당 호출 수에는 1회로만 잡힌다 (QuestionSession 기준)."""
        from .retry import call_with_retry

        return call_with_retry(self.client.chat.completions.create, before=self._limiter.wait,
                               model=config.CHAT_MODEL, messages=messages, **params)

    def complete(self, messages: list[dict], **params) -> tuple[str, dict | None, dict]:
        """(본문, usage, extra) 반환. extra = {'reasoning': 추론 텍스트, 'finish_reason': ...}"""
        from openai import BadRequestError

        params = dict(params)
        if self._drop_reasoning:
            params.pop("reasoning_effort", None)
        try:
            resp = self._create(messages, params)
        except BadRequestError as e:
            if "reasoning_effort" in params and "reasoning" in str(e).lower():
                with self._lock:
                    if not self._drop_reasoning:
                        print(f"[llm] 모델이 reasoning_effort를 거부해서 이후 호출에서는 뺍니다: {e}")
                    self._drop_reasoning = True
                params.pop("reasoning_effort", None)
                resp = self._create(messages, params)
            else:
                raise
        choice = resp.choices[0]
        text = choice.message.content or ""
        usage = resp.usage.model_dump() if getattr(resp, "usage", None) else None
        reasoning = getattr(choice.message, "reasoning", None) or (choice.message.model_extra or {}).get("reasoning")
        return text, usage, {"reasoning": reasoning, "finish_reason": choice.finish_reason}


class MockChat:
    """API 없이 배관을 시험하는 가짜 백엔드. 'Valid letters:' 줄에서 고른 결정적 답을 돌려준다."""

    def complete(self, messages: list[dict], **params) -> tuple[str, dict | None]:
        last = messages[-1]["content"] if messages else ""
        m = re.search(r"Valid letters:\s*([A-J](?:\s*,\s*[A-J])*)", last)
        letters = re.findall(r"[A-J]", m.group(1)) if m else list("ABCD")
        h = int(hashlib.md5(last.encode("utf-8")).hexdigest(), 16)
        letter = letters[h % len(letters)]
        return (f"(mock) placeholder reasoning.\n[ANSWER]: ({letter})", {"prompt_tokens": 0, "completion_tokens": 0},
                {"reasoning": None, "finish_reason": "stop"})


class QuestionSession:
    """문항 1개를 푸는 동안 쓰는 호출 창구. 파이프라인은 이것만 받는다."""

    def __init__(self, backend, question_id: str, max_calls: int = config.MAX_CALLS_PER_QUESTION,
                 defaults: dict | None = None):
        self.backend = backend
        self.question_id = question_id
        self.max_calls = max_calls
        self.defaults = dict(config.DEFAULT_GEN_PARAMS if defaults is None else defaults)
        self.records: list[CallRecord] = []
        self.calls_used = 0
        self.last: CallRecord | None = None      # 직전 호출 기록 (reasoning·finish_reason 확인용)

    @property
    def remaining(self) -> int:
        return self.max_calls - self.calls_used

    def chat(self, messages: list[dict] | str, tag: str = "answer", **params) -> str:
        """LLM 1회 호출. messages가 문자열이면 user 메시지 하나로 감싼다."""
        if isinstance(messages, str):
            messages = [{"role": "user", "content": messages}]
        if self.calls_used >= self.max_calls:
            raise BudgetExceeded(f"{self.question_id}: 문항당 LLM 호출 한도 {self.max_calls}회 초과 (tag={tag})")

        p = {**self.defaults, **params}
        p = {k: v for k, v in p.items() if v is not None}
        if "model" in p:
            raise ValueError("model은 config.CHAT_MODEL로 고정입니다. 인자로 넘기지 마세요.")
        for key in ("max_tokens", "max_completion_tokens"):
            if key in p and int(p[key]) > config.MAX_TOKENS_LIMIT:
                raise ValueError(f"{key}={p[key]} > {config.MAX_TOKENS_LIMIT} (규칙 위반)")
        if int(p.get("n", 1)) != 1:
            raise ValueError("n>1 금지: 여러 샘플이 필요하면 chat()을 여러 번 호출하세요 (호출 수에 포함).")

        self.calls_used += 1
        t0 = time.perf_counter()
        try:
            res = self.backend.complete(messages, **p)
        except Exception as e:  # 기록만 남기고 위로 전달
            self.last = CallRecord(self.question_id, self.calls_used, tag, p, messages, None, None,
                                   round(time.perf_counter() - t0, 3), error=repr(e))
            self.records.append(self.last)
            raise
        text, usage = res[0], res[1]
        extra = res[2] if len(res) > 2 else {}
        self.last = CallRecord(self.question_id, self.calls_used, tag, p, messages, text, usage,
                               round(time.perf_counter() - t0, 3),
                               reasoning=extra.get("reasoning"), finish_reason=extra.get("finish_reason"))
        self.records.append(self.last)
        return text


def make_backend(mock: bool = False):
    return MockChat() if mock else UpstageChat()
