"""팀 누구도 쓰지 않은 MMLU-Pro 문항으로 새 평가셋(fresh) 만들기 (12/03, 아영).

- 원본: data/dev/_cache/mmlu_pro_test.parquet (make_eval500.py가 받아 둔 MMLU-Pro test split)
- 제외: 이 컴퓨터의 data/ 아래 모든 CSV + GitHub의 모든 팀 브랜치(origin/*)의 data/ 아래 모든 CSV에 있는 문항
        (문제 본문 앞 120자 정규화 키, 그리고 question_id 끝 숫자 = MMLU-Pro qid 두 가지로 대조)
- 과목마다 최대 --per-subject개 (기본 60). 남은 문항이 그보다 적은 과목은 남은 만큼만
- 평가 전용. 검색 소스나 예시로 쓰지 말 것.

사용 (NLP 폴더, git fetch origin 한 뒤):
  python scripts\\make_fresh.py                       # data/dev/fresh_mmlu.csv
  python scripts\\make_fresh.py --per-subject 80 --seed 1203
"""
from __future__ import annotations

import argparse
import io
import re
import subprocess
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
SUBJECTS = ["law", "psychology", "business", "philosophy", "history"]
COLUMNS = ["question_id", "prompts", "answers", "domain", "subject", "qtype", "gold_ref", "gold_page", "source", "note"]
_QPREFIX_RE = re.compile(r"^QUESTION\d+\)\s*")
_OPT_RE = re.compile(r"^\([A-J]\)\s", re.M)
_QID_RE = re.compile(r"-(\d+)$")


def _key(text: str) -> str:                       # make_dev._key와 같은 규칙
    return re.sub(r"\W+", "", str(text).lower())[:120]


def _stem(prompt: str) -> str:
    p = _QPREFIX_RE.sub("", str(prompt), count=1)
    m = _OPT_RE.search(p)
    return p[:m.start()] if m else p


def _used_from_df(df: pd.DataFrame, keys: set, qids: set) -> int:
    n = 0
    col = "prompts" if "prompts" in df.columns else ("question" if "question" in df.columns else None)
    if col:
        for v in df[col].dropna():
            keys.add(_key(_stem(v)))
            n += 1
    if "question_id" in df.columns:
        for v in df["question_id"].dropna().astype(str):
            if (m := _QID_RE.search(v)) and re.match(r"^[A-Z]-(LAW|PSY|BUS|PHI|HIS)-", v):
                qids.add(int(m.group(1)))
    if "source" in df.columns:
        for v in df["source"].dropna().astype(str):
            if m := re.search(r"qid=(\d+)", v):
                qids.add(int(m.group(1)))
    return n


def collect_used() -> tuple[set, set]:
    keys, qids = set(), set()
    files = 0
    for f in (ROOT / "data").rglob("*.csv"):           # 이 컴퓨터의 data/ (fresh_* 제외)
        if f.name.startswith("fresh_") or "_cache" in f.parts:
            continue
        try:
            _used_from_df(pd.read_csv(f), keys, qids); files += 1
        except Exception as e:  # noqa: BLE001
            print(f"  건너뜀 {f.name}: {e}")
    branches = subprocess.run(["git", "branch", "-r", "--format=%(refname:short)"], cwd=ROOT,
                              capture_output=True, text=True).stdout.split()
    for b in [b for b in branches if not b.endswith("/HEAD")]:
        names = subprocess.run(["git", "ls-tree", "-r", "--name-only", b, "data"], cwd=ROOT,
                               capture_output=True, text=True).stdout.split("\n")
        for n in [n for n in names if n.endswith(".csv")]:
            raw = subprocess.run(["git", "show", f"{b}:{n}"], cwd=ROOT, capture_output=True).stdout
            try:
                _used_from_df(pd.read_csv(io.BytesIO(raw)), keys, qids); files += 1
            except Exception:  # noqa: BLE001
                pass
    print(f"제외 목록: CSV {files}개에서 문제 키 {len(keys)}개, MMLU-Pro qid {len(qids)}개")
    return keys, qids


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-subject", type=int, default=60)
    ap.add_argument("--seed", type=int, default=1203)
    ap.add_argument("--out", default=str(ROOT / "data" / "dev" / "fresh_mmlu.csv"))
    a = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    cache = ROOT / "data" / "dev" / "_cache" / "mmlu_pro_test.parquet"
    if not cache.exists():
        sys.exit(f"원본이 없습니다: {cache}  (scripts\\make_eval500.py를 실행했던 컴퓨터인지 확인)")
    df = pd.read_parquet(cache)
    df = df[df["category"].isin(SUBJECTS)].copy()
    keys, qids = collect_used()
    used = df["question"].map(lambda t: _key(t) in keys) | df["question_id"].astype(int).isin(qids)
    pool = df[~used]
    avail = pool["category"].value_counts()
    print("과목별 남은 문항:", " / ".join(f"{s} {int(avail.get(s, 0))}" for s in SUBJECTS))

    rows = []
    for subj in SUBJECTS:
        k = min(a.per_subject, int(avail.get(subj, 0)))   # 남은 문항이 적은 과목은 있는 만큼만
        for _, r in pool[pool["category"] == subj].sample(n=k, random_state=a.seed).iterrows():
            opts = list(r["options"])
            letters = "ABCDEFGHIJ"[: len(opts)]
            body = "\n".join(f"({l}) {o}" for l, o in zip(letters, opts))
            rows.append({"question_id": f"F-{subj[:3].upper()}-{int(r['question_id']):05d}",
                         "prompts": f"QUESTION{len(rows) + 1}) {r['question'].strip()}\n{body}",
                         "answers": f"({r['answer']})", "domain": "mmlu", "subject": subj, "qtype": "knowledge",
                         "gold_ref": "", "gold_page": "", "source": f"MMLU-Pro test qid={int(r['question_id'])} ({r['src']})",
                         "note": "fresh (12/03, 팀 미사용)"})
    out = pd.DataFrame(rows, columns=COLUMNS)
    out.to_csv(a.out, index=False, encoding="utf-8")
    print(f"저장: {a.out} ({len(out)}문항) · 과목별", out["subject"].value_counts().to_dict())


if __name__ == "__main__":
    main()
