"""실행 결과에서 폴백 답(모델이 답을 내지 못해 run.py가 채운 글자)을 뺀 정확도를 본다. API 호출 없음.

    python scripts/score_without_fallback.py runs/<run_dir> [runs/<run_dir> ...]

- 폴백 = results.jsonl의 fallback=True (예외로 끝났거나 답을 못 뽑음).
- 그중 API 실패 때문인 것: error가 있거나, info.fallback_cause == "api_failure" (final_ext_qgen 등이 기록).
- 출력: 전체 정확도(run.py와 같음) / 폴백 제외 정확도 / API 실패 문항만 뺀 정확도, 도메인별.
"""
from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path


def is_api_failure(r: dict) -> bool:
    info = r.get("info") or {}
    return bool(r.get("error")) or info.get("fallback_cause") == "api_failure"


def main(argv: list[str]) -> int:
    if not argv:
        print(__doc__)
        return 1
    for d in argv:
        rows = [json.loads(l) for l in (Path(d) / "results.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
        rows = [r for r in rows if r.get("correct") is not None]
        print(f"== {d}  ({len(rows)}문항)")
        groups = defaultdict(list)
        for r in rows:
            groups["ALL"].append(r)
            groups[r.get("domain") or "?"].append(r)
        for g, rs in groups.items():
            fb = [r for r in rs if r["fallback"]]
            api = [r for r in rs if is_api_failure(r)]
            keep_fb = [r for r in rs if not r["fallback"]]
            keep_api = [r for r in rs if not is_api_failure(r)]
            acc = lambda xs: f"{sum(r['correct'] for r in xs)}/{len(xs)} ({100 * sum(r['correct'] for r in xs) / max(len(xs), 1):.1f}%)"
            print(f"  {g:6s} 전체 {acc(rs)} | 폴백 {len(fb)}개(그중 맞은 것 {sum(r['correct'] for r in fb)}) 제외 {acc(keep_fb)} "
                  f"| API 실패 {len(api)}개 제외 {acc(keep_api)}")
        for r in rows:
            if is_api_failure(r) or r["fallback"]:
                info = r.get("info") or {}
                print(f"    {r['question_id']}: fallback={r['fallback']} pred={r['pred']} correct={r['correct']} "
                      f"cause={info.get('fallback_cause') or ('error' if r.get('error') else '')} "
                      f"timeouts={[t['tag'] + '#' + str(t['attempt']) for t in info.get('api_timeouts', [])]}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
