"""실험 2-B-3-C: 외부 전문지식 88문항 답변 성능 (B3 / Dense Q1 + B3 Hybrid × v1·v2-a·v2-b, B-low).

    python scripts/ext_llm_eval.py check            # 메시지 구성 확인 (dense_q1 → 기존 v2a·v2b 실행 입력과 동일한지), API 0회
    python scripts/ext_llm_eval.py run --workers 3  # 고유 입력만 새로 호출 (기존 응답·조건 간 동일 입력 재사용)
    python scripts/ext_llm_eval.py report

- 검색 결과 = results/exp2b3b_query_coverage_dev_v1/retrieval_results.jsonl (2-B-3-B) 그대로. 생성 입력 = Baseline 프롬프트(질문 + 전체 선택지).
- B-low: 1회차 low → 답 없이 length면 2회차 FORCE·none. 한도 미도달 실패·API 오류 = 실패(API 오류는 60초 뒤 그 입력만 재실행, 기록 보존).
- 재사용: 1회차 messages(+ 생성 설정)가 기존 실행(v1 B-low / v2a·v2b Corpus Eval)과 완전히 같으면 그 문항 결과를 그대로 쓴다.
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import csv
import json
import shutil
import sys
import time
import traceback
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from rag import config, prompts  # noqa: E402
from rag.parser import load_questions  # noqa: E402

SRC = ROOT / "results/exp2b3b_query_coverage_dev_v1"
DST = ROOT / "results/exp2b3c_ext_llm_dev_v1"
RUNS = ROOT / "runs/exp2b3c_20261127"
CORP = ["v1", "v2a", "v2b"]
NEW_METHODS = ["bm25_b3", "hyb_q1b3"]
EXISTING = {"v1": ROOT / "runs/20261126-235150_ef_expB_low_lenonly", "v2a": ROOT / "runs/corpus_compare_20261127/20261127-033708_v2a",
            "v2b": ROOT / "runs/corpus_compare_20261127/20261127-035108_v2b"}
GEN = {**config.DEFAULT_GEN_PARAMS}


def jl(p):
    return [json.loads(l) for l in Path(p).read_text(encoding="utf-8").splitlines() if l.strip()]


def load_existing():
    out = {}
    for c, d in EXISTING.items():
        res = {r["question_id"]: r for r in jl(d / "results.jsonl")}
        calls = {}
        for x in jl(d / "calls.jsonl"):
            calls.setdefault(x["question_id"], []).append(x)
        out[c] = (res, calls)
    return out


def build():
    qs = load_questions(ROOT / "data/dev/dev_all.csv")
    rows = {r["question_id"]: r for r in jl(SRC / "retrieval_results.jsonl")}
    ct = {(x["db"], x["id"]): x for x in jl(SRC / "chunk_texts.jsonl")}
    ext = [q for q in qs if rows[q.qid]["route"] == "external"]
    M = {}
    for q in ext:
        for c in CORP:
            for m in ["dense_q1", *NEW_METHODS]:
                ps = [{"id": e[0], "title": ct[(c, e[0])]["title"], "text": ct[(c, e[0])]["text"], "score": e[1]} for e in rows[q.qid]["results"][c][m][:5]]
                M[(q.qid, c, m)] = ([{"role": "system", "content": prompts.SYSTEM_RAG_EXT}, {"role": "user", "content": prompts.user_rag_ext(q, ps)}],
                                    [p["id"] for p in ps])
    return qs, ext, M


def key(msgs):
    return json.dumps({"messages": msgs, "r1": {**GEN, "reasoning_effort": "low"}}, ensure_ascii=False, sort_keys=True)


def cmd_check(a) -> int:
    qs, ext, M = build()
    ex = load_existing()
    for c in CORP:
        same = sum(M[(q.qid, c, "dense_q1")][0] == ex[c][1][q.qid][0]["messages"] for q in ext)
        print(f"{c}: dense_q1 메시지 = 기존 실행 1회차 입력 {same}/{len(ext)}")
    pool = {key(ex[c][1][q.qid][0]["messages"]) for c in CORP for q in ext}
    uniq = {key(M[(q.qid, c, m)][0]) for q in ext for c in CORP for m in NEW_METHODS}
    print(f"새 조건 입력 {len(ext) * 6}개 → 고유 {len(uniq)}개, 그중 기존 응답 재사용 가능 {len(uniq & pool)}개, 새 실행 {len(uniq - pool)}개")
    return 0


def blow(q, msgs, backend, tag):
    from nr_recovery import FORCE
    from rag.answer import extract_letter
    from rag.llm import QuestionSession, audit_scope, http_audit
    from rag.safe_log import scrub
    sess = QuestionSession(backend, q.qid, defaults={**GEN, "reasoning_effort": "low"})
    out = {"pred": None, "answered_round": None, "errors": [], "fail_reason": ""}
    calls = []
    with audit_scope(f"{q.qid}#{tag}"):
        try:
            o1 = sess.chat(msgs, tag="r1_low")
        except Exception as e:
            o1 = None
            out["errors"].append({"round": 1, "error": scrub(f"{type(e).__name__}: {e}\n{traceback.format_exc(limit=1)}")})
        r1 = dict(sess.records[-1].to_dict() if sess.records else {}, round=1)
        calls.append(r1)
        l1, _ = extract_letter(o1, q.letters) if o1 is not None else (None, "api_error")
        l1 = l1 if l1 in q.letters else None
        if l1:
            out.update(pred=l1, answered_round=1)
        elif o1 is None:
            out["fail_reason"] = "r1 API 오류"
        elif r1.get("finish_reason") != "length":
            out["fail_reason"] = f"r1 finish_reason={r1.get('finish_reason')} (한도 미도달) → 실패"
        else:
            pr = f"<previous_visible_response>\n{o1}\n</previous_visible_response>\n" if (o1 or "").strip() else ""
            m2 = [msgs[0], {"role": "user", "content": msgs[1]["content"] + FORCE.format(
                prev=r1.get("reasoning") or "(none — the previous call returned no reasoning)", prev_resp=pr,
                letters="Valid letters: " + ", ".join(q.letters))}]
            try:
                o2 = sess.chat(m2, tag="r2_force", reasoning_effort="none")
            except Exception as e:
                o2 = None
                out["errors"].append({"round": 2, "error": scrub(f"{type(e).__name__}: {e}\n{traceback.format_exc(limit=1)}")})
            r2 = dict(sess.records[-1].to_dict() if sess.records else {}, round=2)
            calls.append(r2)
            l2, _ = extract_letter(o2, q.letters) if o2 is not None else (None, "api_error")
            l2 = l2 if l2 in q.letters else None
            if l2:
                out.update(pred=l2, answered_round=2)
            else:
                out["fail_reason"] = "r2 API 오류" if o2 is None else "r2 답 추출 실패"
    au = http_audit(f"{q.qid}#{tag}")
    out.update(correct=out["pred"] == q.gold, n_calls=sess.calls_used, http_ok=au["ok"], http_failed=au["failed"])
    return out, calls


def cmd_run(a) -> int:
    from rag.llm import make_backend
    qs, ext, M = build()
    Q = {q.qid: q for q in qs}
    ex = load_existing()
    pool = {}
    for c in CORP:
        for q in ext:
            k = key(ex[c][1][q.qid][0]["messages"])
            r = ex[c][0][q.qid]
            pool.setdefault(k, {"source": f"{c}_dense_B-low ({EXISTING[c].relative_to(ROOT)})", "pred": r["pred"], "correct": r["correct"],
                                "answered_round": r["answered_round"], "n_calls": len(ex[c][1][q.qid]), "errors": r.get("errors") or [],
                                "calls": ex[c][1][q.qid]})
    jobs = {}
    for (qid, c, m), (msgs, ids) in M.items():
        if m == "dense_q1":
            continue
        k = key(msgs)
        if k not in pool:
            jobs.setdefault(k, (qid, msgs, f"{c}:{m}"))
    print(f"고유 새 입력 {len(jobs)}개 실행 (workers {a.workers})", flush=True)
    backend = make_backend(a.mock)
    rd = RUNS / f"{time.strftime('%Y%m%d-%H%M%S')}{'_mock' if a.mock else ''}"
    rd.mkdir(parents=True)
    done, retried = {}, []
    todo = list(jobs)
    t0 = time.time()
    for p in range(4):
        if p:
            print(f"API 오류 {len(todo)}개 재실행 {p}회차 (60초 대기)", flush=True)
            time.sleep(60)

        def work(k):
            qid, msgs, first = jobs[k]
            return k, *blow(Q[qid], msgs, backend, f"c3c:{first}")

        with cf.ThreadPoolExecutor(max_workers=a.workers) as exr:
            for n, (k, out, calls) in enumerate(exr.map(work, todo), 1):
                if k in done:
                    retried.append({"pass": p, "question_id": jobs[k][0], "first_condition": jobs[k][2], "previous": done[k][0], "previous_calls": done[k][1]})
                done[k] = (out, calls)
                if n % 50 == 0:
                    print(f"[{n}/{len(todo)}] {time.time() - t0:.0f}s", flush=True)
        todo = [k for k in done if done[k][0]["errors"] and done[k][0]["pred"] is None]
        if not todo:
            break
    wall = round(time.time() - t0, 1)
    with open(rd / "unique_inputs.jsonl", "w", encoding="utf-8") as f:
        for k, (out, calls) in done.items():
            f.write(json.dumps({"question_id": jobs[k][0], "first_condition": jobs[k][2], "result": out, "calls": calls}, ensure_ascii=False, default=str) + "\n")
    with open(rd / "api_error_attempts.jsonl", "w", encoding="utf-8") as f:
        for x in retried:
            f.write(json.dumps(x, ensure_ascii=False, default=str) + "\n")
    res = []
    for (qid, c, m), (msgs, ids) in M.items():
        if m == "dense_q1":
            continue                                     # 기존 Dense는 기존 실행 결과를 그대로 쓴다(report)
        k = key(msgs)
        if k in pool:
            x = pool[k]
            res.append({"question_id": qid, "corpus": c, "method": m, "gold": Q[qid].gold, "pred": x["pred"], "correct": x["correct"],
                        "answered_round": x["answered_round"], "reused_from": x["source"], "new_call": False, "n_calls": x["n_calls"],
                        "r1_finish": x["calls"][0].get("finish_reason"), "errors": x["errors"], "top5": ids,
                        "completion_tokens": sum((cc.get("usage") or {}).get("completion_tokens", 0) for cc in x["calls"]),
                        "reasoning_tokens": sum(((cc.get("usage") or {}).get("completion_tokens_details") or {}).get("reasoning_tokens", 0) or 0 for cc in x["calls"]),
                        "prompt_tokens": sum((cc.get("usage") or {}).get("prompt_tokens", 0) for cc in x["calls"])})
        else:
            out, calls = done[k]
            first = jobs[k][2]
            res.append({"question_id": qid, "corpus": c, "method": m, "gold": Q[qid].gold, "pred": out["pred"], "correct": out["correct"],
                        "answered_round": out["answered_round"], "reused_from": "" if first == f"{c}:{m}" else f"shared:{first}",
                        "new_call": first == f"{c}:{m}", "n_calls": len(calls), "r1_finish": calls[0].get("finish_reason"), "errors": out["errors"],
                        "fail_reason": out["fail_reason"], "top5": ids,
                        "completion_tokens": sum((cc.get("usage") or {}).get("completion_tokens", 0) for cc in calls),
                        "reasoning_tokens": sum(((cc.get("usage") or {}).get("completion_tokens_details") or {}).get("reasoning_tokens", 0) or 0 for cc in calls),
                        "prompt_tokens": sum((cc.get("usage") or {}).get("prompt_tokens", 0) for cc in calls)})
    with open(rd / "condition_results.jsonl", "w", encoding="utf-8") as f:
        for r in res:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    (rd / "config.json").write_text(json.dumps({"experiment": "2-B-3-C", "retrieval": str((SRC / "retrieval_results.jsonl").relative_to(ROOT)),
                                                 "gen_r1": {**GEN, "reasoning_effort": "low"}, "gen_r2": {**GEN, "reasoning_effort": "none"},
                                                 "workers": a.workers, "unique_new_inputs": len(jobs), "wall_s": wall, "api_error_reruns": len(retried),
                                                 "reuse_pool": {c: str(d.relative_to(ROOT)) for c, d in EXISTING.items()}, "mock": a.mock},
                                                ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"RUN_DIR {rd.relative_to(ROOT)}  새 입력 {len(jobs)}  호출 {sum(len(v[1]) for v in done.values())}  wall {wall}s  재실행 {len(retried)}")
    return 0


def wcsv(p, rows):
    cols = []
    for r in rows:
        for c in r:
            if c not in cols:
                cols.append(c)
    with open(p, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for r in rows:
            w.writerow({k: (json.dumps(v, ensure_ascii=False) if isinstance(v, (list, dict)) else v) for k, v in r.items()})


def st(r):
    if r["pred"] is None:
        return "F_api" if r["errors"] else "F_ext"
    return "O" if r["correct"] else "X"


def cmd_report(a) -> int:
    rd = sorted(d for d in RUNS.iterdir() if d.is_dir() and not d.name.endswith("_mock"))[-1]
    qs, ext, M = build()
    ex = load_existing()
    base = {json.loads(l)["question_id"]: json.loads(l) for l in (ROOT / "runs/20261126-135621_baseline_v0_dev_v1/results.jsonl").read_text(encoding="utf-8").splitlines()}
    subj = {q.qid: q.meta.get("subject") for q in qs}
    R = {(r["question_id"], r["corpus"], r["method"]): r for r in jl(rd / "condition_results.jsonl")}
    # 기존 Dense = 기존 실행 결과(실제 입력): v1은 Baseline 실행 질의 벡터 기준 입력
    for c in CORP:
        for q in ext:
            x, cs = ex[c][0][q.qid], ex[c][1][q.qid]
            R[(q.qid, c, "dense_existing")] = {"question_id": q.qid, "corpus": c, "method": "dense_existing", "gold": q.gold, "pred": x["pred"],
                                               "correct": x["correct"], "answered_round": x["answered_round"], "errors": x.get("errors") or [],
                                               "n_calls": len(cs), "r1_finish": cs[0].get("finish_reason"), "reused_from": "기존 실행", "new_call": False,
                                               "completion_tokens": sum((cc.get("usage") or {}).get("completion_tokens", 0) for cc in cs),
                                               "reasoning_tokens": sum(((cc.get("usage") or {}).get("completion_tokens_details") or {}).get("reasoning_tokens", 0) or 0 for cc in cs),
                                               "prompt_tokens": sum((cc.get("usage") or {}).get("prompt_tokens", 0) for cc in cs)}
    meths = ["dense_existing", *NEW_METHODS]
    ev = {(r["question_id"], r["corpus"], r["method"]): r for r in csv.DictReader(open(SRC / "evidence_coverage.csv", encoding="utf-8"))}
    cc = {(r["question_id"], r["corpus"], r["method"]): r for r in csv.DictReader(open(SRC / "document_concentration.csv", encoding="utf-8"))}
    if DST.exists():
        shutil.rmtree(DST)
    (DST / "texts").mkdir(parents=True)
    shutil.copy2(rd / "unique_inputs.jsonl", DST / "texts" / "new_llm_calls_unique_inputs.jsonl")
    shutil.copy2(rd / "api_error_attempts.jsonl", DST / "texts" / "api_error_attempts.jsonl")
    shutil.copy2(rd / "config.json", DST / "run_config.json")
    # 정확도
    acc = []
    for c in CORP:
        for m in meths:
            rs = [R[(q.qid, c, m)] for q in ext]
            row = {"corpus": c, "method": m, "correct": sum(r["correct"] for r in rs), "n": len(rs), "acc": round(100 * sum(r["correct"] for r in rs) / len(rs), 2)}
            for s in ["law", "psychology", "business", "philosophy", "history"]:
                row[s] = sum(R[(q.qid, c, m)]["correct"] for q in ext if subj[q.qid] == s)
            row.update({"r1_length": sum(r["r1_finish"] == "length" for r in rs), "llm_calls": sum(r["n_calls"] for r in rs),
                        "new_calls": sum(r["n_calls"] for r in rs if r.get("new_call")), "reused": sum(bool(r["reused_from"]) and not r.get("new_call") for r in rs),
                        "completion_tokens": sum(r["completion_tokens"] for r in rs), "reasoning_tokens": sum(r["reasoning_tokens"] for r in rs),
                        "prompt_tokens": sum(r["prompt_tokens"] for r in rs), "extraction_failed": [r["question_id"] for r in rs if st(r) == "F_ext"],
                        "api_failed": [r["question_id"] for r in rs if st(r) == "F_api"]})
            acc.append(row)
    wcsv(DST / "accuracy.csv", acc)
    # 전이
    tr, trs = [], {}
    pairs = [(("dense_existing", c), (m, c)) for c in CORP for m in NEW_METHODS] + [(("bm25_b3", c), ("hyb_q1b3", c)) for c in CORP] + \
            [((m, "v1"), (m, c)) for m in NEW_METHODS for c in ("v2a", "v2b")]
    for (ma, ca), (mb, cb) in pairs:
        name = f"{ca}:{ma}→{cb}:{mb}"
        t = Counter()
        lists = {}
        for q in ext:
            a_, b_ = R[(q.qid, ca, ma)], R[(q.qid, cb, mb)]
            s = f"{st(a_)}→{st(b_)}"
            t[s] += 1
            lists.setdefault(s, []).append(q.qid)
            if st(a_) != st(b_):
                ea, eb = ev.get((q.qid, ca, ma if ma != "dense_existing" else "dense_q1")), ev.get((q.qid, cb, mb))
                tr.append({"pair": name, "question_id": q.qid, "subject": subj[q.qid], "gold": q.gold, "pred_a": a_["pred"], "pred_b": b_["pred"],
                           "transition": s, "same_top5": M[(q.qid, ca, ma if ma != "dense_existing" else "dense_q1")][1] == M[(q.qid, cb, mb)][1],
                           "evidence_a": (ea["level"] + ":" + str(ea["hit5"] if ea["level"] == "FULL" else ea["partial_hit5"])) if ea else "",
                           "evidence_b": (eb["level"] + ":" + str(eb["hit5"] if eb["level"] == "FULL" else eb["partial_hit5"])) if eb else "",
                           "conan_b": cc.get((q.qid, cb, mb), {}).get("conan_nara", ""), "max_same_source_b": cc.get((q.qid, cb, mb), {}).get("max_same_source", ""),
                           "r1_finish_a": a_["r1_finish"], "r1_finish_b": b_["r1_finish"]})
        trs[name] = {"counts": dict(t), "O→X": sorted(lists.get("O→X", [])), "X→O": sorted(lists.get("X→O", []))}
    wcsv(DST / "state_transition.csv", tr)
    # 근거와 정답
    er = []
    for q in ext:
        for c in CORP:
            for m in meths:
                e = ev.get((q.qid, c, m if m != "dense_existing" else "dense_q1"))
                if not e:
                    continue
                r = R[(q.qid, c, m)]
                er.append({"question_id": q.qid, "corpus": c, "method": m, "level": e["level"],
                           "evidence_in_top5": (e["hit5"] if e["level"] == "FULL" else e["partial_hit5"]), "first_evidence_rank": e["first_evidence_rank"],
                           "state": st(r), "pred": r["pred"], "gold": q.gold})
    wcsv(DST / "evidence_vs_answer.csv", er)
    # 문항별
    pq = []
    for q in ext:
        row = {"question_id": q.qid, "subject": subj[q.qid], "gold": q.gold}
        for c in CORP:
            for m in meths:
                r = R[(q.qid, c, m)]
                row[f"{c}:{m}"] = f"{st(r)}:{r['pred']}" + ("" if not r.get("reused_from") or m == "dense_existing" else f"[{'재사용' if not r.get('new_call') else ''}]")
                if m != "dense_existing":
                    row[f"{c}:{m}_source"] = "신규" if r.get("new_call") else r.get("reused_from")
                    d = cc.get((q.qid, c, m), {})
                    row[f"{c}:{m}_conan"] = d.get("conan_nara", "")
                    row[f"{c}:{m}_max_same_source"] = d.get("max_same_source", "")
        pq.append(row)
    wcsv(DST / "per_question.csv", pq)
    with open(DST / "condition_results.jsonl", "w", encoding="utf-8") as f:
        for k in sorted(R):
            f.write(json.dumps(R[k], ensure_ascii=False) + "\n")
    # 근거-정답 집계
    eva = {}
    for c in CORP:
        for m in meths:
            rs = [x for x in er if x["corpus"] == c and x["method"] == m]
            for lvl in ("FULL", "PARTIAL_ONLY"):
                sub = [x for x in rs if x["level"] == lvl]
                hit = [x for x in sub if str(x["evidence_in_top5"]) == "True"]
                miss = [x for x in sub if str(x["evidence_in_top5"]) != "True"]
                eva[f"{c}:{m}:{lvl}"] = {"n": len(sub), "hit": len(hit), "hit_correct": sum(x["state"] == "O" for x in hit),
                                         "miss": len(miss), "miss_correct": sum(x["state"] == "O" for x in miss)}
    stats = {"run_dir": str(rd.relative_to(ROOT)), "accuracy": acc, "transitions": trs, "evidence_answer": eva}
    (DST / "stats.json").write_text(json.dumps(stats, ensure_ascii=False, indent=1), encoding="utf-8")
    for r in acc:
        print(r["corpus"], r["method"], r["correct"], r["acc"], {s: r[s] for s in ["law", "psychology", "business", "philosophy", "history"]},
              "len", r["r1_length"], "calls", r["llm_calls"], "new", r["new_calls"], "reuse", r["reused"], "reas", r["reasoning_tokens"], r["extraction_failed"], r["api_failed"])
    for k, v in trs.items():
        print(k, v["counts"], "O→X", v["O→X"], "X→O", v["X→O"])
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    sp.add_parser("check")
    r = sp.add_parser("run"); r.add_argument("--workers", type=int, default=3); r.add_argument("--mock", action="store_true")
    sp.add_parser("report")
    a = ap.parse_args()
    return {"check": cmd_check, "run": cmd_run, "report": cmd_report}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
