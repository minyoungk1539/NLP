"""최종 보고서 표 집계: 파이프라인 × 데이터셋 × 과목 정확도 (여러 실행은 문항×실행 평균). 결과를 ys/final/agg.json에 저장."""
import glob
import json
from collections import defaultdict

SUBJ = {"LAW": "법", "PSY": "심리", "BUS": "경영", "PHI": "철학", "HIS": "역사"}
SUBJ_FULL = {"law": "LAW", "psychology": "PSY", "business": "BUS", "philosophy": "PHI", "history": "HIS"}


def rdir(pattern):
    ds = sorted(glob.glob(f"runs/{pattern}"))
    return ds[-1] if ds else None


def results(d, prefix=None):
    out = []
    for r in map(json.loads, open(d + "/results.jsonl", encoding="utf-8")):
        if prefix and not r["question_id"].startswith(prefix):
            continue
        out.append(r)
    return out


# (pipeline label) -> set -> list of run dir patterns (+ optional id prefix)
P = {
    "llm_only": {
        "given": ["*_llm_only_dall_r1", "*_llm_only_dall_r2"],
        "big": ["*_llm_only_big_r1"], "hold": ["20261124-045100_llm_only_r1", "20261124-045429_llm_only_r2"],
        "big2": ["*_llm_only_big2_r1"], "lock": ["*_llm_only_lock_r1"]},
    "rag_baseline": {
        "given": ["*_rag_baseline_dall_r1", "*_rag_baseline_dall_r2"],
        "big": ["*_rag_baseline_big_r1"], "hold": ["20261124-045245_rag_baseline_r1", "20261124-045613_rag_baseline_r2"],
        "big2": ["*_rag_baseline_big2_r1"], "lock": ["*_rag_baseline_lock_r1"]},
    "ys_repro": {
        "given": ["*_ys_repro_dall_r1", "*_ys_repro_dall_r2"],
        "big": ["*_ys_repro_big_r1", "*_ys_repro_big_r2"], "hold": ["*_ys_repro_hold_r1", "*_ys_repro_hold_r2"],
        "big2": ["*_ys_repro_big2_r1"], "lock": ["*_ys_repro_lock_r1"]},
    "ys_noctx_fx": {
        "given": ["*_ys_noctx_fx_dall_r1", "*_ys_noctx_fx_dall_r2"],
        "big": ["*_ys_noctx_fx_rp_big_r1", "*_ys_noctx_fx_rp_big_r2"], "hold": ["*_ys_noctx_fx_rp_hold_r1", "*_ys_noctx_fx_rp_hold_r2"],
        "big2": ["*_ys_noctx_fx_rp_big2_r1"], "lock": ["*_ys_noctx_fx_lock_r1"]},
    "ys_noctx_sc_fx": {
        "given": ["*_ys_noctx_sc_fx_dall_r1", "*_ys_noctx_sc_fx_dall_r2"],
        "big": ["*_ys_noctx_sc_fx_rp_big_r1", "*_ys_noctx_sc_fx_rp_big_r2"],
        "hold": ["*_ys_noctx_sc_fx_rp_hold_r1", "*_ys_noctx_sc_fx_rp_hold_r2"],
        "big2": ["*_ys_noctx_sc_fx_rp_big2_r1"], "lock": ["*_ys_noctx_sc_fx_lock_r1", "*_ys_noctx_sc_fx_lock_r2"]},
    "ys_sc_perm_fx": {
        "given": ["*_ys_sc_perm_fx_dall_r1", "*_ys_sc_perm_fx_dall_r2"],
        "big": [("*_ys_sc_perm_p650_r1", "B-")], "hold": [("*_ys_sc_perm_p650_r1", "H-")],
        "big2": ["*_ys_sc_perm_fx_big2_r1", "*_ys_sc_perm_fx_big2_r2"], "lock": ["*_ys_sc_perm_fx_lock_r1", "*_ys_sc_perm_fx_lock_r2"]},
}

import pandas as pd
_g = pd.read_csv("data/dev/dev_all.csv")
GSUB = dict(zip(_g.question_id, _g.subject))
agg = {}
for p, sets in P.items():
    agg[p] = {}
    for s, pats in sets.items():
        runs = []
        for pat in pats:
            pat, pre = pat if isinstance(pat, tuple) else (pat, None)
            d = rdir(pat)
            if d:
                runs.append(results(d, pre))
        if not runs:
            continue
        cell = defaultdict(lambda: [0, 0])
        calls = [0, 0]
        accs = []
        for R in runs:
            accs.append(round(100 * sum(r["correct"] for r in R) / len(R), 2))
            for r in R:
                keys = ["ALL"]
                if s == "given":
                    keys.append("ewha" if r["domain"] == "ewha" else "mmlu")
                    if r["question_id"].startswith("S-"):
                        keys += ["off", "off_" + ("ewha" if r["domain"] == "ewha" else "mmlu")]
                    if r["domain"] == "mmlu":
                        keys.append(SUBJ_FULL[GSUB[r["question_id"]]])
                else:
                    keys.append(r["question_id"].split("-")[1])
                for k in keys:
                    cell[k][0] += r["correct"]; cell[k][1] += 1
                calls[0] += r["calls"]; calls[1] += 1
        agg[p][s] = {"runs": len(runs), "run_acc": accs, "calls": round(calls[0] / calls[1], 2),
                     **{k: [round(100 * c / n, 1), n // len(runs)] for k, (c, n) in cell.items()}}

json.dump(agg, open("ys/final/agg.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
for p, sets in agg.items():
    for s, v in sets.items():
        print(f"{p:15} {s:6} runs={v['runs']} {v['run_acc']} calls={v['calls']} " +
              " ".join(f"{k}:{v[k][0]}({v[k][1]})" for k in v if k not in ("runs", "run_acc", "calls")))
