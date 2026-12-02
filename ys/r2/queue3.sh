#!/bin/bash
# queue2.sh RPM "variants" "srcs"  — skips finished
RPM=$1; SP=$2; VARS=$3; SRCS=$4
for v in $VARS; do for s in $SRCS; do
  [ -f ys/r2/out/${v}_${s}.csv ] && continue
  src=$(basename $(ls -d runs/*_${SP}_${s} | tail -1))
  case $s in big2_*) inp=data/dev/dev_mmlu_big2.csv;; big_*) inp=data/dev/dev_mmlu_big.csv;; hold_*) inp=data/dev/dev_mmlu_holdout.csv;; esac
  UPSTAGE_CHAT_RPM=$RPM python ys/r2/replay_run.py $src --pipeline $v --input $inp --output ys/r2/out/${v}_${s}.csv --workers 12 --run-name rp_${s} > ys/r2/logs/${v}_${s}.log 2>&1
  echo "$(date +%T) $v $s $(grep '정확도' ys/r2/logs/${v}_${s}.log | head -1) $(tail -1 ys/r2/logs/${v}_${s}.log)"
done; done
