"""gen_hybrid_law의 법 문제 키워드 판정을 CSV의 subject 열과 비교한다 (API 호출 없음).

    python scripts/check_law_keywords.py data/dev/dev_mmlu88.csv
    python scripts/check_law_keywords.py <csv> --show      # 놓친 법 문항·잘못 잡은 문항의 키워드까지

subject가 law인 문항 중 몇 개를 법으로 잡는지(재현), 다른 과목에서 몇 개를 잘못 잡는지(오탐)를 센다.
"""
from __future__ import annotations

import argparse
import csv
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from rag.parser import load_questions  # noqa: E402
from rag.pipelines.gen_hybrid_law import LAW_MIN_KEYWORDS, is_law_question  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("csv")
    ap.add_argument("--show", action="store_true")
    args = ap.parse_args()

    subj = {r["question_id"]: (r.get("subject") or "").strip()
            for r in csv.DictReader(open(args.csv, encoding="utf-8-sig"))}
    qs = load_questions(args.csv)
    total, caught, found_by = Counter(), Counter(), {}
    for q in qs:
        s = subj.get(q.qid, "?")
        law, found = is_law_question(q)
        total[s] += 1
        caught[s] += law
        found_by[q.qid] = (s, law, found, q.stem)

    print(f"{args.csv}: {len(qs)}문항, 기준 서로 다른 키워드 {LAW_MIN_KEYWORDS}개 이상")
    print(f"{'subject':12s} {'문항':>4s} {'법으로 판정':>10s}")
    for s in sorted(total):
        print(f"{s:12s} {total[s]:4d} {caught[s]:10d}  ({100 * caught[s] / total[s]:.1f}%)")
    n_law = total.get("law", 0)
    fp = sum(caught[s] for s in total if s != "law")
    n_other = sum(total[s] for s in total if s != "law")
    print(f"\nlaw 재현: {caught.get('law', 0)}/{n_law}   다른 과목 오탐: {fp}/{n_other}")
    if args.show:
        print("\n[놓친 law 문항]")
        for qid, (s, law, found, stem) in found_by.items():
            if s == "law" and not law:
                print(f"  {qid:12s} {found} | {stem[:90]!r}")
        print("\n[법으로 잘못 잡은 다른 과목 문항]")
        for qid, (s, law, found, stem) in found_by.items():
            if s != "law" and law:
                print(f"  {qid:12s} {s:11s} {found} | {stem[:90]!r}")


if __name__ == "__main__":
    main()
