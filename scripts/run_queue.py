"""실험 큐: 파이프라인을 하나씩 순서대로 실행한다. 이미 끝난 (파이프라인, 입력, 실행 이름)은 건너뛴다.

    python scripts/run_queue.py --input data/dev/dev_all.csv --workers 5 v11_concise:r1 v11_concise:r2

중간에 끊겨도 같은 명령을 다시 실행하면 남은 것부터 이어진다. 로그: runs/queue_logs/
"""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent


def done(pipeline: str, name: str, input_name: str) -> bool:
    lb = ROOT / "runs" / "leaderboard.csv"
    if not lb.exists():
        return False
    df = pd.read_csv(lb, encoding="utf-8-sig")
    hit = df[(df["pipeline"] == pipeline) & (df["note"] == name) & (df["input"] == input_name)
             & ~df["mock"].astype(bool) & ~df["subset"].astype(bool)]
    return len(hit) > 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("jobs", nargs="+", help="pipeline:runname")
    ap.add_argument("--input", default="data/dev/dev_all.csv")
    ap.add_argument("--workers", type=int, default=5)
    args = ap.parse_args()

    logs = ROOT / "runs" / "queue_logs"
    logs.mkdir(parents=True, exist_ok=True)
    inp = Path(args.input).name
    failed = 0
    for job in args.jobs:
        pipeline, name = job.split(":")
        if done(pipeline, name, inp):
            print(f"[skip] {job} ({inp}) 이미 완료", flush=True)
            continue
        print(f"[start] {job} ({inp})", flush=True)
        tag = f"{Path(inp).stem}_{pipeline}_{name}"
        with open(logs / f"{tag}.log", "w", encoding="utf-8") as f:
            rc = subprocess.run([sys.executable, "-X", "utf8", "run.py", "--input", args.input, "--pipeline", pipeline,
                                 "--workers", str(args.workers), "--run-name", name, "--quiet",
                                 "--output", str(logs / f"responses_{tag}.csv")],
                                cwd=ROOT, stdout=f, stderr=subprocess.STDOUT).returncode
        failed += rc != 0
        print(f"[done] {job} exit={rc}", flush=True)
        if rc == 0:
            df = pd.read_csv(ROOT / "runs" / "leaderboard.csv", encoding="utf-8-sig")
            print(df.iloc[-1][["pipeline", "note", "acc", "acc_ewha", "acc_mmlu", "avg_calls", "max_calls",
                               "fallbacks", "sec"]].to_dict(), flush=True)
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
