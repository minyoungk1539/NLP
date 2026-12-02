#!/bin/bash
# usage: queue_replay.sh RPM "variant1 variant2" "src_tag1 src_tag2"   (src_tag: big_r1 -> runs/*ys_noctx_sc_big_r1)
RPM=$1; VARS=$2; SRCS=$3
for v in $VARS; do for s in $SRCS; do
  src=$(basename $(ls -d runs/*_ys_noctx_sc_${s} | tail -1))
  case $s in big_*) inp=data/dev/dev_mmlu_big.csv;; hold_*) inp=data/dev/dev_mmlu_holdout.csv;; big2_*) inp=data/dev/dev_mmlu_big2.csv;; esac
  UPSTAGE_CHAT_RPM=$RPM python ys/r2/replay_run.py $src --pipeline $v --input $inp --output ys/r2/out/${v}_${s}.csv --workers 12 --run-name rp_${s} > ys/r2/logs/${v}_${s}.log 2>&1
  echo "$(date +%T) $v $s $(grep '정확도' ys/r2/logs/${v}_${s}.log | head -1) $(tail -1 ys/r2/logs/${v}_${s}.log)"
done; done
