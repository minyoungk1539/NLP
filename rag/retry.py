"""일시적 API 오류(429 속도 제한, 연결 끊김, 타임아웃, 5xx)를 길게 기다렸다 다시 보내는 공통 재시도.

SDK 자체 재시도는 수 초 안에 끝나서 Wi-Fi 끊김·분당 한도에는 부족하다.
거절·실패한 요청은 모델이 답을 만들지 않았으므로, 호출 수는 QuestionSession에서 1회로만 센다.
"""
from __future__ import annotations

import time

BACKOFF_S = (5, 10, 20, 30, 45, 60)          # 합계 약 3분


def is_transient(e: Exception) -> bool:
    try:
        from openai import APIConnectionError, APITimeoutError, InternalServerError, RateLimitError
    except ImportError:
        return False
    return isinstance(e, (RateLimitError, APIConnectionError, APITimeoutError, InternalServerError))


def call_with_retry(fn, *args, before=None, **kwargs):
    for attempt in range(len(BACKOFF_S) + 1):
        if before:
            before()
        try:
            return fn(*args, **kwargs)
        except Exception as e:
            if attempt == len(BACKOFF_S) or not is_transient(e):
                raise
            time.sleep(BACKOFF_S[attempt])
