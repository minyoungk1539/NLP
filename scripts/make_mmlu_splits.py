"""MMLU-Pro 평가 데이터 나누기: mmlu_val(튜닝·오류 분석) / mmlu_test(최종 확인 전용).

    python scripts/make_mmlu_splits.py              # 과목당 val 60, test 60, seed 2026

원칙
- 원본: MMLU-Pro test split 중 과제 5과목(law, psychology, business, philosophy, history).
- 공식 연습 문항(test_samples*.csv)은 모두 제외 (따로 참고용으로 씀).
- 이미 실험에서 본 문항(dev_mmlu.csv 75 + dev_mmlu_holdout.csv 150)은 전부 val로 보낸다.
  → test에는 한 번도 보지 않은 문항만 들어간다.
- 과목당 같은 수 (공식 연습 13문항이 과목별로 고르게 뽑힌 것과 맞춤). 과목 안에서는 무작위라 원본의 출처(src) 비율을 따른다.
- 두 파일 모두 평가용. 검색 소스나 few-shot 예시로 쓰면 규칙 위반(0점).
- mmlu_test는 최종 후보 확인에만 쓴다. 이 점수를 보고 설정을 고치지 말 것.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd  # noqa: E402

from rag import config  # noqa: E402
from rag.parser import load_questions  # noqa: E402
from scripts.make_dev import COLUMNS, SUBJECTS, _key, fetch_mmlu_pro  # noqa: E402


def to_rows(part: pd.DataFrame, prefix: str, note: str) -> list[dict]:
    rows = []
    for _, r in part.iterrows():
        opts = list(r["options"])
        letters = "ABCDEFGHIJ"[: len(opts)]
        body = "\n".join(f"({l}) {o}" for l, o in zip(letters, opts))
        rows.append({
            "question_id": f"{prefix}-{r['category'][:3].upper()}-{int(r['question_id']):05d}",
            "prompts": f"QUESTION{len(rows) + 1}) {r['question'].strip()}\n{body}",
            "answers": f"({r['answer']})", "domain": "mmlu", "subject": r["category"], "qtype": "knowledge",
            "gold_ref": "", "gold_page": "", "source": f"MMLU-Pro test qid={int(r['question_id'])} ({r['src']})",
            "note": note,
        })
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-subject", type=int, default=60)
    ap.add_argument("--seed", type=int, default=2026)
    args = ap.parse_args()
    n = args.per_subject

    df = fetch_mmlu_pro(config.DEV_DIR / "_cache" / "mmlu_pro_test.parquet")
    df = df[df["category"].isin(SUBJECTS)].copy()
    practice = []
    for f in ("test_samples.csv", "test_samples_students.csv"):
        practice += [q for q in load_questions(config.DATA_DIR / f) if q.lang == "en"]
    pkeys = {_key(q.stem) for q in practice}
    df = df[~df["question"].map(_key).isin(pkeys)]

    seen = set()
    for f in ("dev_mmlu.csv", "dev_mmlu_holdout.csv"):
        s = pd.read_csv(config.DEV_DIR / f)["source"].str.extract(r"qid=(\d+)")[0].dropna().astype(int)
        seen |= set(s)
    df["seen"] = df["question_id"].isin(seen)

    val_rows, test_rows, manifest = [], [], {"seed": args.seed, "per_subject": n, "subjects": {}}
    for subj in SUBJECTS:
        part = df[df["category"] == subj].sample(frac=1.0, random_state=args.seed)     # 과목 안에서 섞기
        old = part[part["seen"]]
        new = part[~part["seen"]]
        if len(old) > n:
            raise SystemExit(f"{subj}: 이미 본 문항 {len(old)}개가 val 크기 {n}보다 많음")
        val = pd.concat([old, new.iloc[: n - len(old)]])
        test = new.iloc[n - len(old): n - len(old) + n]
        assert len(test) == n and not set(val["question_id"]) & set(test["question_id"])
        val_rows += to_rows(val.sort_values("question_id"), "V", "val")
        test_rows += to_rows(test.sort_values("question_id"), "T", "test-locked")
        manifest["subjects"][subj] = {"val_seen": int(len(old)), "val_new": int(n - len(old)), "test": n,
                                      "pool": int(len(part))}

    pd.DataFrame(val_rows, columns=COLUMNS).to_csv(config.DEV_DIR / "mmlu_val.csv", index=False, encoding="utf-8")
    pd.DataFrame(test_rows, columns=COLUMNS).to_csv(config.DEV_DIR / "mmlu_test.csv", index=False, encoding="utf-8")
    (config.DEV_DIR / "mmlu_splits.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(manifest, ensure_ascii=False, indent=2))
    print(f"mmlu_val {len(val_rows)}문항, mmlu_test {len(test_rows)}문항")


if __name__ == "__main__":
    main()
