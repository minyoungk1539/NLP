"""Solar API가 reasoning 내용을 응답에 돌려주는지 확인한다 (rag/llm.py는 건드리지 않음).

    python scripts/probe_reasoning.py                              # M-LAW-01880, M-LAW-01757
    python scripts/probe_reasoning.py --ids M-LAW-01880 --csv data/dev/eval_law100.csv

gen_hybrid의 첫 추론 호출과 같은 요청을 보낸다:
  system = SYSTEM_GENERAL + BRIEF_THINKING, user = _user(q),
  reasoning_effort low, max_tokens 4096, temperature 0.
문항마다 API를 1번 호출한다. 출력:
  - message.model_dump()의 키와 값 길이 (SDK가 모르는 필드도 model_dump에 들어간다)
  - 원본 JSON의 choices[0]·message 키 (SDK 파싱 전에 무엇이 왔는지)
  - finish_reason, usage 전체
  - reasoning / reasoning_content 류 필드의 앞 500자·뒤 500자
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from rag import config  # noqa: E402
from rag.parser import load_questions  # noqa: E402
from rag.pipelines.mmlu_exp import BRIEF_THINKING, SYSTEM_GENERAL, _user  # noqa: E402

PARAMS = {"reasoning_effort": "low", "max_tokens": 4096, "temperature": 0.0}
REASONING_HINTS = ("reason", "think", "thought")


def _len(v) -> str:
    if v is None:
        return "None"
    if isinstance(v, str):
        return f"str {len(v)}자"
    if isinstance(v, (list, dict)):
        return f"{type(v).__name__} {len(v)}개 / json {len(json.dumps(v, ensure_ascii=False))}자"
    return f"{type(v).__name__} {v!r}"


def _head_tail(name: str, v) -> None:
    s = v if isinstance(v, str) else json.dumps(v, ensure_ascii=False)
    print(f"\n  --- {name}: {len(s)}자 ---")
    if len(s) <= 1000:
        print(s)
    else:
        print("  [앞 500자]\n" + s[:500])
        print("  [뒤 500자]\n" + s[-500:])


def probe(client, q) -> None:
    messages = [{"role": "system", "content": SYSTEM_GENERAL + BRIEF_THINKING},
                {"role": "user", "content": _user(q)}]
    raw = client.chat.completions.with_raw_response.create(model=config.CHAT_MODEL, messages=messages, **PARAMS)
    raw_json = json.loads(raw.text)
    resp = raw.parse()
    choice = resp.choices[0]
    msg = choice.message.model_dump()

    print(f"\n{'=' * 80}\n{q.qid}  (model {config.CHAT_MODEL}, {PARAMS})")
    print("\n[원본 JSON 키]")
    print("  응답 최상위:", list(raw_json))
    rc = (raw_json.get("choices") or [{}])[0]
    print("  choices[0]:", list(rc))
    print("  choices[0].message:", list(rc.get("message") or {}))

    print("\n[message.model_dump() 키와 길이]")
    for k, v in msg.items():
        print(f"  {k:20s} {_len(v)}")
    print(f"\nfinish_reason: {choice.finish_reason}")
    print("usage:", json.dumps(resp.usage.model_dump() if resp.usage else None, ensure_ascii=False, indent=2))

    found = {k: v for k, v in msg.items() if any(h in k.lower() for h in REASONING_HINTS)}
    for k, v in (rc.get("message") or {}).items():         # SDK가 빠뜨린 필드가 있을 때 대비
        if any(h in k.lower() for h in REASONING_HINTS) and k not in found:
            found[k] = v
    for k, v in rc.items():                                 # choice 수준 필드
        if k != "message" and any(h in k.lower() for h in REASONING_HINTS):
            found[f"choices[0].{k}"] = v
    print("\n[reasoning 류 필드]", list(found) or "없음")
    for k, v in found.items():
        if v not in (None, "", [], {}):
            _head_tail(k, v)
        else:
            print(f"  {k}: 비어 있음 ({_len(v)})")
    _head_tail("content", msg.get("content") or "")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default=str(config.DEV_DIR / "eval_law100.csv"))
    ap.add_argument("--ids", nargs="+", default=["M-LAW-01880", "M-LAW-01757"])
    a = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    by_id = {q.qid: q for q in load_questions(a.csv)}
    missing = [i for i in a.ids if i not in by_id]
    if missing:
        sys.exit(f"{a.csv}에 없는 문항: {missing}")

    from openai import OpenAI
    client = OpenAI(api_key=config.get_api_key(), base_url=config.BASE_URL, timeout=180, max_retries=3)
    for qid in a.ids:
        probe(client, by_id[qid])


if __name__ == "__main__":
    main()
