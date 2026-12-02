"""오류 분석·비교용 MMLU-Pro 추가 표본: 기존 dev/holdout/mmlu_test/mmlu_val·연습 문항과 겹치지 않게 과목당 N문항."""
import re, sys
from pathlib import Path
sys.path.insert(0, ".")
import pandas as pd
from rag import config
from rag.parser import load_questions
from scripts.make_dev import COLUMNS, SUBJECTS, _key, fetch_mmlu_pro

N = int(sys.argv[1]) if len(sys.argv) > 1 else 100
df = fetch_mmlu_pro(config.DEV_DIR / "_cache" / "mmlu_pro_test.parquet")
df = df[df["category"].isin(SUBJECTS)].copy()
used = set()
for f in ("dev_mmlu", "dev_mmlu_holdout", "mmlu_test", "mmlu_val", "dev_mmlu_big"):
    used |= set(pd.read_csv(config.DEV_DIR / f"{f}.csv")["source"].str.extract(r"qid=(\d+)")[0].dropna().astype(int))
practice = []
for f in ("test_samples.csv", "test_samples_students.csv"):
    practice += [q for q in load_questions(config.DATA_DIR / f) if q.lang == "en"]
pkeys = {_key(q.stem) for q in practice}
df = df[~df["question_id"].isin(used) & ~df["question"].map(_key).isin(pkeys)]
rows = []
for subj in SUBJECTS:
    part = df[df["category"] == subj].sample(n=N, random_state=1203)
    for _, r in part.iterrows():
        opts = list(r["options"]); letters = "ABCDEFGHIJ"[: len(opts)]
        body = "\n".join(f"({l}) {o}" for l, o in zip(letters, opts))
        rows.append({"question_id": f"C-{subj[:3].upper()}-{int(r['question_id']):05d}",
                     "prompts": f"QUESTION{len(rows) + 1}) {r['question'].strip()}\n{body}",
                     "answers": f"({r['answer']})", "domain": "mmlu", "subject": subj, "qtype": "knowledge",
                     "gold_ref": "", "gold_page": "", "source": f"MMLU-Pro test qid={int(r['question_id'])} ({r['src']})",
                     "note": "big2"})
out = config.DEV_DIR / "dev_mmlu_big2.csv"
pd.DataFrame(rows, columns=COLUMNS).to_csv(out, index=False, encoding="utf-8")
print(len(rows), out, "remaining pool", df.category.value_counts().to_dict())
