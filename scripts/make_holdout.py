"""MMLU-Pro 확인용 추가 표본(dev_mmlu_holdout.csv): 기존 개발셋·연습 문항과 겹치지 않게 과목당 N문항.

    python scripts/make_holdout.py --per-subject 30 --seed 7

개발셋(88문항)만으로는 실행 간 흔들림(±2~3%p)이 커서, 최종 후보 비교는 이 표본에서 한 번 더 확인한다.
이 파일도 평가용이다. 검색 소스에 넣지 말 것.
"""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd  # noqa: E402

from rag import config  # noqa: E402
from rag.parser import load_questions  # noqa: E402
from scripts.make_dev import COLUMNS, SUBJECTS, _key, fetch_mmlu_pro  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-subject", type=int, default=30)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--out", default=str(config.DEV_DIR / "dev_mmlu_holdout.csv"))
    args = ap.parse_args()

    df = fetch_mmlu_pro(config.DEV_DIR / "_cache" / "mmlu_pro_test.parquet")
    df = df[df["category"].isin(SUBJECTS)].copy()
    used = set(pd.read_csv(config.DEV_DIR / "dev_mmlu.csv")["source"].str.extract(r"qid=(\d+)")[0].dropna().astype(int))
    practice = []
    for f in ("test_samples.csv", "test_samples_students.csv"):
        practice += [q for q in load_questions(config.DATA_DIR / f) if q.lang == "en"]
    pkeys = {_key(q.stem) for q in practice}
    df = df[~df["question_id"].isin(used) & ~df["question"].map(_key).isin(pkeys)]

    rows = []
    for subj in SUBJECTS:
        part = df[df["category"] == subj].sample(n=args.per_subject, random_state=args.seed)
        for _, r in part.iterrows():
            opts = list(r["options"])
            letters = "ABCDEFGHIJ"[: len(opts)]
            body = "\n".join(f"({l}) {o}" for l, o in zip(letters, opts))
            rows.append({
                "question_id": f"H-{subj[:3].upper()}-{int(r['question_id']):05d}",
                "prompts": f"QUESTION{len(rows) + 1}) {r['question'].strip()}\n{body}",
                "answers": f"({r['answer']})", "domain": "mmlu", "subject": subj, "qtype": "knowledge",
                "gold_ref": "", "gold_page": "", "source": f"MMLU-Pro test qid={int(r['question_id'])} ({r['src']})",
                "note": "holdout",
            })
    pd.DataFrame(rows, columns=COLUMNS).to_csv(args.out, index=False, encoding="utf-8")
    print(f"{len(rows)}문항 → {args.out}")


if __name__ == "__main__":
    main()
