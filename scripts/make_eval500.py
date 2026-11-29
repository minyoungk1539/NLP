"""평가용 MMLU 표본 만들기: eval_mmlu500.csv(5과목 × 100) + eval_law100.csv(그중 law 100).

    python scripts/make_eval500.py                       # 과목당 100문항, seed 7
    python scripts/make_eval500.py --per-subject 50 --seed 11

- make_dev.py와 같은 원본(MMLU-Pro test split)·같은 열 형식·같은 prompts 포맷.
- 제외: test_samples.csv, test_samples_students.csv, data/dev/dev_mmlu.csv, data/dev/dev_mmlu88.csv에 있는 문항.
  질문 본문 키(make_dev._key)가 같거나, question_id의 MMLU-Pro qid(M-LAW-00911 → 911)가 같으면 제외한다.
- 기존 dev 파일(dev_mmlu.csv, dev_mmlu88.csv, dev_all.csv …)은 읽기만 하고 고치지 않는다.
  make_dev.py의 build_mmlu는 dev_mmlu.csv를 덮어쓰는 main()과 묶여 있지 않아 그대로 재사용하지 않고, 같은 규칙으로 따로 뽑는다.
- prompts의 QUESTIONn 번호는 파일마다 1부터 다시 매긴다 (eval_law100.csv도 1–100).
- 이 파일들도 '평가용'이다. 검색 소스(인덱스)에 넣지 말 것.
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

sys.path.insert(0, str(Path(__file__).resolve().parent))
from make_dev import COLUMNS, SUBJECTS, _key, fetch_mmlu_pro  # noqa: E402

EXCLUDE_FILES = [config.DATA_DIR / "test_samples.csv", config.DATA_DIR / "test_samples_students.csv",
                 config.DEV_DIR / "dev_mmlu.csv", config.DEV_DIR / "dev_mmlu88.csv"]
_QID_RE = re.compile(r"^M-[A-Z]{3}-(\d+)$")
_QPREFIX_RE = re.compile(r"^QUESTION\d+\)\s*")


def excluded_keys() -> tuple[set[str], set[int]]:
    keys, qids = set(), set()
    for f in EXCLUDE_FILES:
        qs = load_questions(f)
        keys |= {_key(q.stem) for q in qs}
        qids |= {int(m.group(1)) for q in qs if (m := _QID_RE.match(q.qid or ""))}
        print(f"제외 목록: {f.relative_to(config.DATA_DIR.parent)} {len(qs)}문항")
    return keys, qids


def build(per_subject: int, seed: int) -> pd.DataFrame:
    df = fetch_mmlu_pro(config.DEV_DIR / "_cache" / "mmlu_pro_test.parquet")
    keys, qids = excluded_keys()
    df = df[df["category"].isin(SUBJECTS)].copy()
    df["_k"] = df["question"].map(_key)
    drop = df["_k"].isin(keys) | df["question_id"].astype(int).isin(qids)
    print(f"5과목 MMLU-Pro {len(df)}문항 중 제외 {int(drop.sum())}개 → 후보 {int((~drop).sum())}개")
    df = df[~drop]

    rows = []
    for subj in SUBJECTS:
        part = df[df["category"] == subj].sample(n=per_subject, random_state=seed)
        for _, r in part.iterrows():
            opts = list(r["options"])
            letters = "ABCDEFGHIJ"[: len(opts)]
            body = "\n".join(f"({l}) {o}" for l, o in zip(letters, opts))
            rows.append({
                "question_id": f"M-{subj[:3].upper()}-{int(r['question_id']):05d}",
                "prompts": f"QUESTION{len(rows) + 1}) {r['question'].strip()}\n{body}",
                "answers": f"({r['answer']})",
                "domain": "mmlu", "subject": subj,
                "qtype": "knowledge", "gold_ref": "", "gold_page": "",
                "source": f"MMLU-Pro test qid={int(r['question_id'])} ({r['src']})",
                "note": "",
            })
    out = pd.DataFrame(rows, columns=COLUMNS)
    dup = out["question_id"].duplicated()
    if dup.any():
        sys.exit(f"question_id 중복: {out.loc[dup, 'question_id'].tolist()[:5]}")
    return out


def renumber(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy().reset_index(drop=True)
    df["prompts"] = [f"QUESTION{i + 1}) " + _QPREFIX_RE.sub("", p, count=1) for i, p in enumerate(df["prompts"])]
    return df


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-subject", type=int, default=100)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--out", default=str(config.DEV_DIR / "eval_mmlu500.csv"))
    ap.add_argument("--law-out", default=str(config.DEV_DIR / "eval_law100.csv"))
    a = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    protected = {p.resolve() for p in config.DEV_DIR.glob("dev_*.csv")}
    for p in (a.out, a.law_out):
        if Path(p).resolve() in protected:
            sys.exit(f"기존 dev 파일에는 쓰지 않습니다: {p}")

    ev = build(a.per_subject, a.seed)
    ev.to_csv(a.out, index=False, encoding="utf-8")
    law = renumber(ev[ev["subject"] == "law"])
    law.to_csv(a.law_out, index=False, encoding="utf-8")
    print(f"저장: {a.out} ({len(ev)}문항), {a.law_out} ({len(law)}문항)")

    print("\n과목별 개수:", " / ".join(f"{s} {n}" for s, n in ev["subject"].value_counts()[SUBJECTS].items()))
    letters = list("ABCDEFGHIJ")
    gold = ev["answers"].str.strip("()")
    print("정답 글자 분포 (전체)")
    print("  " + " ".join(f"{c}:{int((gold == c).sum()):3d}" for c in letters))
    print("과목별 정답 글자 분포")
    for s in SUBJECTS:
        g = gold[ev["subject"] == s]
        print(f"  {s:11s}" + " ".join(f"{c}:{int((g == c).sum()):2d}" for c in letters))
    n_opts = ev["prompts"].map(lambda p: len(re.findall(r"^\([A-J]\) ", p, flags=re.M)))
    print("보기 개수 분포:", dict(sorted(n_opts.value_counts().items())))


if __name__ == "__main__":
    main()
