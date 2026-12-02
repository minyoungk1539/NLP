#!/bin/bash
# wait for slots, then run locked-test pipelines sequentially with given RPM
RPM=$1; shift
for p in "$@"; do
  [ -f ys/r2/out/${p}_lock_r1.csv ] && continue
  UPSTAGE_CHAT_RPM=$RPM PYTHONUNBUFFERED=1 python run.py --pipeline $p --input data/dev/mmlu_test.csv --output ys/r2/out/${p}_lock_r1.csv --workers 16 --run-name lock_r1 > ys/r2/logs/${p}_lock_r1.log 2>&1
  echo "$(date +%T) $p $(grep '정확도' ys/r2/logs/${p}_lock_r1.log | head -1)"
done
