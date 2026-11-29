"""실험 2-C-1: Raw Pre-Retrieval Reasoning (외부 88문항, Corpus v1, B-low 답변). 진단용으로 v2-b 검색만 추가(LLM 호출 없음).

    python scripts/raw_preretrieval.py analyze --workers 4   # 검색 전 분석 176회 (none·low, 같은 프롬프트)
    python scripts/raw_preretrieval.py embed                 # 생성 질의 임베딩 (solar-embedding-2-query, 유료 소액)
    python scripts/raw_preretrieval.py retrieve              # Dense·B3 × (v1, 진단 v2-b) 검색, API 0회
    python scripts/raw_preretrieval.py answer --workers 4    # B-low 답변 (기존 응답·조건 간 동일 입력 재사용)
    python scripts/raw_preretrieval.py report

- 분석 프롬프트 = 사용자 지정 Raw 프롬프트 + 파싱용 최소 형식(4개 항목 제목). 판단 지침 없음. system 메시지 없음.
- 분석이 한도에 도달하거나 질의를 파싱하지 못하면 Q1(질문 + 전체 선택지)로 대체하고 기록(재호출 없음).
- 생성 질의는 수정하지 않는다. Dense = 생성 질의 임베딩, BM25 = B3(질의 토큰 중복 제거, k1 1.2, b 0.75). Top-5.
- 답변 = Baseline 외부 프롬프트(원문 질문 + 전체 선택지 + Top-5), 분석 내용은 넣지 않음. 문항당 최대 3회(분석 1 + 답변 2).
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import csv
import json
import re
import shutil
import sys
import time
import traceback
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from rag import config, prompts  # noqa: E402
from rag.chroma_store import ExactChromaIndex  # noqa: E402
from rag.parser import load_questions  # noqa: E402

RUNS = ROOT / "runs/exp2c1_20261127"
DST = ROOT / "results/exp2c1_raw_preretrieval_dev_v1"
B3B = ROOT / "results/exp2b3b_query_coverage_dev_v1"
C3C = ROOT / "results/exp2b3c_ext_llm_dev_v1"
GEN = {**config.DEFAULT_GEN_PARAMS}
EFFORTS = ["none", "low"]
RAW_PROMPT = """Analyze the question and determine what information should be retrieved to answer it.

Return the following:
- Information needed
- Search query
- Relevant academic field
- Recommended retrieval method (Dense or BM25)

Question:
{question_with_choices}"""
FORMAT_NOTE = """

Use exactly this output format (one search query only):
Information needed: <text>
Search query: <text>
Relevant academic field: <text>
Recommended retrieval method: <Dense or BM25>"""


def jl(p):
    return [json.loads(l) for l in Path(p).read_text(encoding="utf-8").splitlines() if l.strip()]


def ext_questions():
    qs = load_questions(ROOT / "data/dev/dev_all.csv")
    rows = {r["question_id"]: r for r in jl(B3B / "retrieval_results.jsonl")}
    return qs, [q for q in qs if rows[q.qid]["route"] == "external"]


PROMPT_TEMPLATE = RAW_PROMPT          # 2-C-2(guided)는 실행기에서 바꾼다
EXTRA_POOL: list = []                 # 답변 재사용 풀에 더할 unique_inputs.jsonl 경로들


def analysis_messages(q):
    return [{"role": "user", "content": PROMPT_TEMPLATE.format(question_with_choices=q.render()) + FORMAT_NOTE}]


FIELD_RE = {"info": r"information needed", "query": r"search query", "field": r"relevant academic field", "method": r"recommended retrieval method"}


def parse(text: str | None) -> dict:
    out = {k: None for k in FIELD_RE}
    out["method_norm"] = None
    if not text:
        return out
    t = text.replace("**", "").replace("__", "")
    heads = []
    for k, p in FIELD_RE.items():
        m = re.search(rf"(?im)^[\s\-#>*\d.]*{p}\s*(?:\([^)]*\))?\s*[:：]\s*", t)
        if m:
            heads.append((m.start(), m.end(), k))
    heads.sort()
    for i, (s, e, k) in enumerate(heads):
        end = heads[i + 1][0] if i + 1 < len(heads) else len(t)
        out[k] = t[e:end].strip().strip('"').strip() or None
    if out["method"]:
        mm = out["method"].lower()
        out["method_norm"] = "Dense" if "dense" in mm and "bm25" not in mm else ("BM25" if "bm25" in mm and "dense" not in mm else "UNCLEAR")
    else:
        out["method_norm"] = None
    if out["query"]:
        out["query"] = out["query"].splitlines()[0].strip().strip('"').strip("`").strip()
    return out


def cmd_analyze(a) -> int:
    from rag.llm import QuestionSession, audit_scope, http_audit, make_backend
    from rag.safe_log import scrub
    qs, ext = ext_questions()
    RUNS.mkdir(parents=True, exist_ok=True)
    backend = make_backend(False)
    jobs = [(q, e) for e in EFFORTS for q in ext]

    def work(job):
        q, e = job
        sess = QuestionSession(backend, q.qid, defaults={**GEN, "reasoning_effort": e})
        err = None
        with audit_scope(f"{q.qid}#pre{e}"):
            try:
                out = sess.chat(analysis_messages(q), tag=f"pre_{e}")
            except Exception as ex:
                out, err = None, scrub(f"{type(ex).__name__}: {ex}\n{traceback.format_exc(limit=1)}")
        rec = sess.records[-1].to_dict() if sess.records else {}
        au = http_audit(f"{q.qid}#pre{e}")
        return {"question_id": q.qid, "effort": e, "error": err, "http_ok": au["ok"], "http_failed": au["failed"], "call": rec}

    R = {}
    todo = jobs
    t0 = time.time()
    for p in range(4):
        if p:
            print(f"API 오류 {len(todo)}건 재실행 (60초 대기)", flush=True)
            time.sleep(60)
        with cf.ThreadPoolExecutor(max_workers=a.workers) as ex:
            for r in ex.map(work, todo):
                k = (r["question_id"], r["effort"])
                if k in R:
                    r["previous_attempts"] = R[k].get("previous_attempts", []) + [{k2: v for k2, v in R[k].items() if k2 != "previous_attempts"}]
                R[k] = r
        todo = [(q, e) for (q, e) in jobs if R[(q.qid, e)]["error"]]
        if not todo:
            break
    with open(RUNS / "analysis_calls.jsonl", "w", encoding="utf-8") as f:
        for q, e in jobs:
            f.write(json.dumps(R[(q.qid, e)], ensure_ascii=False, default=str) + "\n")
    print(f"분석 호출 {len(R)}건, {time.time() - t0:.0f}s")
    return build_analyses()


def build_analyses() -> int:
    """analysis_calls.jsonl → analyses.jsonl (파싱·대체 판정, API 0회)."""
    qs, ext = ext_questions()
    Q = {q.qid: q for q in qs}
    R = {(r["question_id"], r["effort"]): r for r in jl(RUNS / "analysis_calls.jsonl")}
    jobs = [(Q[k[0]], k[1]) for k in R]
    rows = []
    for q, e in jobs:
        r = R[(q.qid, e)]
        c = r["call"]
        p = parse(c.get("output"))
        fb = ""
        if r["error"]:
            fb = "api_error"
        elif c.get("finish_reason") == "length":
            fb = "length"
        elif not p["query"]:
            fb = "no_query"
        rows.append({"question_id": q.qid, "effort": e, "finish_reason": c.get("finish_reason"), "fallback": fb,
                     "query_used": q.render() if fb else p["query"], **{k: p[k] for k in ("info", "query", "field", "method", "method_norm")},
                     "usage": c.get("usage"), "has_reasoning": bool(c.get("reasoning")), "reasoning_chars": len(c.get("reasoning") or ""),
                     "latency_s": c.get("latency_s")})
    with open(RUNS / "analyses.jsonl", "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"분석 {len(rows)}건, 대체 {Counter(r['fallback'] for r in rows)}, 추천 {Counter((r['effort'], r['method_norm']) for r in rows)}")
    return 0


def cmd_embed(a) -> int:
    from rag.corpus_manager import metered_embedder
    rows = jl(RUNS / "analyses.jsonl")
    texts = sorted({r["query_used"] for r in rows})
    e = metered_embedder()
    vecs = e._embed(texts, config.EMBED_QUERY_MODEL)
    np.savez(RUNS / "qvecs_generated.npz", texts=np.array(texts, dtype=object), vecs=vecs.astype(np.float32))
    rep = {"unique_queries": len(texts), "requests": e.requests, "tokens": e.tokens, "usd": round(e.tokens / 1e6 * 0.02, 6), "model": config.EMBED_QUERY_MODEL}
    (RUNS / "embed_usage.json").write_text(json.dumps(rep, ensure_ascii=False, indent=1), encoding="utf-8")
    print(rep)
    return 0


def cmd_retrieve(a) -> int:
    from query_ablation_eval import BM25X
    from hybrid_retrieval_eval import tokenize
    rows = jl(RUNS / "analyses.jsonl")
    z = np.load(RUNS / "qvecs_generated.npz", allow_pickle=True)
    vec = {str(t): v for t, v in zip(z["texts"], z["vecs"])}
    z1 = np.load(ROOT / "runs/corpus_compare_20261127/qvecs_dev_v1.npz", allow_pickle=True)
    q1vec = {str(k): v for k, v in zip(z1["qids"], z1["vecs"])}       # 대체(Q1) 문항은 기존 저장 Q1 벡터 = Control과 같은 Dense
    out = []
    meta = {}
    for c, p in [("v1", "chroma_db"), ("v2b", "chroma_db_v2b")]:
        ix = ExactChromaIndex(config.EXT_COLLECTION, ROOT / p)
        bm = BM25X(ix.docs)
        for r in rows:
            qt = r["query_used"]
            d = ix.top_k(q1vec[r["question_id"]] if r["fallback"] else vec[qt], 50)
            sc = bm.score_vec(tokenize(qt), True)
            o = np.argsort(-sc, kind="stable")[:50]
            b = [(int(i), float(sc[i])) for i in o if sc[i] > 0]
            for i, _ in d[:5] + b[:5]:
                m = ix.metas[i] or {}
                meta[(c, ix.ids[i])] = {"db": c, "id": ix.ids[i], "source_id": m.get("source_id"), "title": m.get("title", ""), "domain": m.get("domain"), "text": ix.docs[i]}
            out.append({"question_id": r["question_id"], "effort": r["effort"], "corpus": c, "query": qt, "fallback": r["fallback"],
                        "query_tokens": tokenize(qt), "query_tokens_dedup": sorted(set(tokenize(qt))),
                        "dense": [[ix.ids[i], round(s, 6)] for i, s in d], "bm25_b3": [[ix.ids[i], round(s, 6)] for i, s in b]})
        del ix, bm
        print(f"{c} 검색 완료", flush=True)
    with open(RUNS / "retrieval_results.jsonl", "w", encoding="utf-8") as f:
        for r in out:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    with open(RUNS / "chunk_texts.jsonl", "w", encoding="utf-8") as f:
        for k in sorted(meta):
            f.write(json.dumps(meta[k], ensure_ascii=False) + "\n")
    return 0


def key(msgs):
    return json.dumps({"messages": msgs, "r1": {**GEN, "reasoning_effort": "low"}}, ensure_ascii=False, sort_keys=True)


def build_answer_inputs():
    qs, ext = ext_questions()
    Q = {q.qid: q for q in qs}
    ret = {(r["question_id"], r["effort"], r["corpus"]): r for r in jl(RUNS / "retrieval_results.jsonl")}
    ct = {(x["db"], x["id"]): x for x in jl(RUNS / "chunk_texts.jsonl")}
    M = {}
    for q in ext:
        for e in EFFORTS:
            r = ret[(q.qid, e, "v1")]
            for m in ("dense", "bm25_b3"):
                ps = [{"id": x[0], "title": ct[("v1", x[0])]["title"], "text": ct[("v1", x[0])]["text"], "score": x[1]} for x in r[m][:5]]
                M[(q.qid, e, m)] = ([{"role": "system", "content": prompts.SYSTEM_RAG_EXT}, {"role": "user", "content": prompts.user_rag_ext(q, ps)}],
                                    [p["id"] for p in ps])
    return Q, ext, M


def cmd_answer(a) -> int:
    from ext_llm_eval import blow
    from rag.llm import make_backend
    Q, ext, M = build_answer_inputs()
    pool = {}
    # 기존 응답: v1 Dense B-low, 2-B-3-C 새 입력(v1·v2a·v2b B3·Hybrid)
    d = ROOT / "runs/20261126-235150_ef_expB_low_lenonly"
    res = {r["question_id"]: r for r in jl(d / "results.jsonl")}
    calls = {}
    for x in jl(d / "calls.jsonl"):
        calls.setdefault(x["question_id"], []).append(x)
    for q in ext:
        r = res[q.qid]
        pool.setdefault(key(calls[q.qid][0]["messages"]), {"source": "v1_dense_B-low", "out": {"pred": r["pred"], "correct": r["correct"],
                                                         "answered_round": r["answered_round"], "errors": r.get("errors") or []}, "calls": calls[q.qid]})
    for x in [y for f in [ROOT / "runs/exp2b3c_20261127/20261127-134136/unique_inputs.jsonl", *EXTRA_POOL] for y in jl(f)]:
        pool.setdefault(key(x["calls"][0]["messages"]), {"source": f"{x.get('_src', '2-B-3-C')}:{x['first_condition']}", "out": x["result"], "calls": x["calls"]})
    jobs = {}
    for (qid, e, m), (msgs, ids) in M.items():
        k = key(msgs)
        if k not in pool:
            jobs.setdefault(k, (qid, msgs, f"{e}:{m}"))
    print(f"답변 입력 {len(M)}개 → 고유 새 입력 {len(jobs)}개 (재사용 가능 {sum(key(v[0]) in pool for v in M.values())})", flush=True)
    backend = make_backend(False)
    rd = RUNS / f"answer_{time.strftime('%Y%m%d-%H%M%S')}"
    rd.mkdir(parents=True)
    done, retried, todo = {}, [], list(jobs)
    t0 = time.time()
    for p in range(4):
        if p:
            print(f"API 오류 {len(todo)}건 재실행 (60초 대기)", flush=True)
            time.sleep(60)

        def work(k):
            qid, msgs, first = jobs[k]
            return k, *blow(Q[qid], msgs, backend, f"c1:{first}")

        with cf.ThreadPoolExecutor(max_workers=a.workers) as ex:
            for n, (k, out, cs) in enumerate(ex.map(work, todo), 1):
                if k in done:
                    retried.append({"pass": p, "question_id": jobs[k][0], "previous": done[k][0], "previous_calls": done[k][1]})
                done[k] = (out, cs)
                if n % 50 == 0:
                    print(f"[{n}/{len(todo)}] {time.time() - t0:.0f}s", flush=True)
        todo = [k for k in done if done[k][0]["errors"] and done[k][0]["pred"] is None]
        if not todo:
            break
    with open(rd / "unique_inputs.jsonl", "w", encoding="utf-8") as f:
        for k, (out, cs) in done.items():
            f.write(json.dumps({"question_id": jobs[k][0], "first_condition": jobs[k][2], "result": out, "calls": cs}, ensure_ascii=False, default=str) + "\n")
    with open(rd / "api_error_attempts.jsonl", "w", encoding="utf-8") as f:
        for x in retried:
            f.write(json.dumps(x, ensure_ascii=False, default=str) + "\n")
    rows = []
    for (qid, e, m), (msgs, ids) in M.items():
        k = key(msgs)
        if k in pool:
            x = pool[k]; out, cs, src, new = x["out"], x["calls"], x["source"], False
        else:
            out, cs = done[k]; first = jobs[k][2]; new = first == f"{e}:{m}"; src = "" if new else f"shared:{first}"
        rows.append({"question_id": qid, "effort": e, "method": m, "gold": Q[qid].gold, "pred": out["pred"], "correct": out["pred"] == Q[qid].gold,
                     "answered_round": out.get("answered_round"), "errors": out.get("errors") or [], "fail_reason": out.get("fail_reason", ""),
                     "source": src or "new", "new_call": new, "n_calls": len(cs), "r1_finish": cs[0].get("finish_reason"), "top5": ids,
                     "completion_tokens": sum((c.get("usage") or {}).get("completion_tokens", 0) for c in cs),
                     "reasoning_tokens": sum(((c.get("usage") or {}).get("completion_tokens_details") or {}).get("reasoning_tokens", 0) or 0 for c in cs),
                     "prompt_tokens": sum((c.get("usage") or {}).get("prompt_tokens", 0) for c in cs)})
    with open(rd / "condition_results.jsonl", "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    (rd / "config.json").write_text(json.dumps({"unique_new_inputs": len(jobs), "workers": a.workers, "wall_s": round(time.time() - t0, 1),
                                                 "api_error_reruns": len(retried)}, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"RUN_DIR {rd.relative_to(ROOT)} 새 입력 {len(jobs)} 호출 {sum(len(v[1]) for v in done.values())} {time.time() - t0:.0f}s")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    x = sp.add_parser("analyze"); x.add_argument("--workers", type=int, default=4)
    sp.add_parser("parse")
    sp.add_parser("report")
    sp.add_parser("embed")
    sp.add_parser("retrieve")
    x = sp.add_parser("answer"); x.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    if a.cmd == "parse":
        return build_analyses()
    if a.cmd == "report":
        return cmd_report(a)
    return {"analyze": cmd_analyze, "embed": cmd_embed, "retrieve": cmd_retrieve, "answer": cmd_answer}[a.cmd](a)



# ───────────────────────── 보고서 ─────────────────────────
CG = ["S-004", "S-024", "M-LAW-00911", "M-LAW-00963", "M-LAW-00974", "M-LAW-01323", "M-LAW-01451", "M-BUS-00271", "M-BUS-00307", "M-BUS-00624",
      "M-HIS-04746", "M-HIS-04762", "M-HIS-04809", "M-HIS-04823", "M-HIS-04940", "M-HIS-05045", "M-PHI-10783", "M-PHI-10832", "M-PHI-10850",
      "M-PHI-10970", "M-PHI-11105", "M-PHI-11210", "M-PSY-02055", "M-PSY-02057", "M-PSY-02632", "M-PSY-02694"]
DOM = {"law": "Law", "psychology": "Psychology", "business": "Business/Accounting", "philosophy": "Philosophy", "history": "History/Anthropology"}
V2B_ONLY = {"us-constitution-annotated-2022", "nara-constitution-transcript"}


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


def registry():
    reg = json.loads((ROOT / "records/exp2b3_20261127/evidence_registry.json").read_text(encoding="utf-8"))
    for k, v in json.loads((ROOT / "records/exp2b3b_20261127/evidence_additions.json").read_text(encoding="utf-8")).items():
        if k.startswith("_"):
            continue
        r = reg.setdefault(k, {"full_groups": [], "partial": []})
        if v.get("full_groups"):
            r["full_groups"] = v["full_groups"]; r["full_groups_corpora"] = v.get("full_groups_corpora")
        r["partial"] = sorted(set(r.get("partial", [])) | set(v.get("partial", [])))
    for add in sorted(ROOT.glob("runs/exp2c*_20261127/evidence_additions_*.json")):
        for k, v in json.loads(add.read_text(encoding="utf-8")).items():
            if k.startswith("_"):
                continue
            r = reg.setdefault(k, {"full_groups": [], "partial": []})
            if v.get("full_groups"):
                r["full_groups"] = v["full_groups"]; r["full_groups_corpora"] = v.get("full_groups_corpora")
            r["partial"] = sorted(set(r.get("partial", [])) | set(v.get("partial", [])))
    return reg


def option_profile(q, query_tokens):
    from hybrid_retrieval_eval import tokenize
    stem = set(tokenize(q.stem))
    opt = {L: set(tokenize(t)) - stem for L, t in q.options.items()}
    qt = set(query_tokens)
    cov = {}
    for L, s in opt.items():
        others = set().union(*[v for K, v in opt.items() if K != L]) if len(opt) > 1 else set()
        dist = s - others
        cov[L] = round(len(dist & qt) / len(dist), 3) if dist else 0.0
    opt_tokens = set().union(*opt.values()) if opt else set()
    return {"option_token_share": round(len(qt & opt_tokens) / max(len(qt), 1), 3), "stem_token_share": round(len(qt & stem) / max(len(qt), 1), 3),
            "option_distinct_coverage": cov}


def cmd_report(a) -> int:
    from hybrid_retrieval_eval import tokenize, cnum
    qs, ext = ext_questions()
    Q = {q.qid: q for q in qs}
    base = {json.loads(l)["question_id"]: json.loads(l) for l in (ROOT / "runs/20261126-135621_baseline_v0_dev_v1/results.jsonl").read_text(encoding="utf-8").splitlines()}
    subj = {q.qid: q.meta.get("subject") for q in qs}
    an = {(r["question_id"], r["effort"]): r for r in jl(RUNS / "analyses.jsonl")}
    calls = {(r["question_id"], r["effort"]): r for r in jl(RUNS / "analysis_calls.jsonl")}
    ret = {(r["question_id"], r["effort"], r["corpus"]): r for r in jl(RUNS / "retrieval_results.jsonl")}
    ct = {(x["db"], x["id"]): x for x in jl(RUNS / "chunk_texts.jsonl")}
    b3b = {r["question_id"]: r for r in jl(B3B / "retrieval_results.jsonl")}
    ct_b = {(x["db"], x["id"]): x for x in jl(B3B / "chunk_texts.jsonl")}
    ad = sorted(d for d in RUNS.iterdir() if d.is_dir() and d.name.startswith("answer_"))[-1]
    A = {(r["question_id"], r["effort"], r["method"]): r for r in jl(ad / "condition_results.jsonl")}
    # 대조군: Dense = 기존 v1 B-low(실제 입력), B3 = 2-B-3-C v1 bm25_b3
    c3 = {(r["question_id"], r["corpus"], r["method"]): r for r in jl(C3C / "condition_results.jsonl")}
    for q in ext:
        A[(q.qid, "control", "dense")] = {**c3[(q.qid, "v1", "dense_existing")], "top5": [x[0] for x in b3b[q.qid]["results"]["v1"]["dense_q1"][:5]]}
        A[(q.qid, "control", "bm25_b3")] = c3[(q.qid, "v1", "bm25_b3")]
    reg = registry()
    conds = [("control", "dense"), ("control", "bm25_b3"), ("none", "dense"), ("none", "bm25_b3"), ("low", "dense"), ("low", "bm25_b3")]

    def top(qid, e, m, corpus="v1", n=5):
        if e == "control":
            mm = "dense_q1" if m == "dense" else "bm25_b3"
            if corpus == "v1" and m == "dense":
                return [x[0] for x in b3b[qid]["results"]["v1"]["dense_q1"][:n]]
            return [x[0] for x in b3b[qid]["results"][corpus][mm][:n]]
        return [x[0] for x in ret[(qid, e, corpus)][m][:n]]

    def meta(corpus, cid):
        return ct.get((corpus, cid)) or ct_b.get((corpus, cid)) or {}

    if DST.exists():
        shutil.rmtree(DST)
    (DST / "texts").mkdir(parents=True)
    (DST / "query_embeddings").mkdir()
    shutil.copy2(RUNS / "qvecs_generated.npz", DST / "query_embeddings" / "generated_queries.npz")
    shutil.copy2(RUNS / "embed_usage.json", DST / "query_embeddings" / "embed_usage.json")
    shutil.copy2(RUNS / "analysis_calls.jsonl", DST / "texts" / "pre_retrieval_calls.jsonl")
    shutil.copy2(ad / "unique_inputs.jsonl", DST / "texts" / "answer_calls_unique_inputs.jsonl")
    shutil.copy2(ad / "api_error_attempts.jsonl", DST / "texts" / "answer_api_error_attempts.jsonl")
    shutil.copy2(RUNS / "retrieval_results.jsonl", DST / "retrieval_results.jsonl")
    shutil.copy2(RUNS / "chunk_texts.jsonl", DST / "chunk_texts.jsonl")
    # ── 분석 ──
    pre = []
    for q in ext:
        for e in EFFORTS:
            r, c = an[(q.qid, e)], calls[(q.qid, e)]["call"]
            u = r["usage"] or {}
            qt = tokenize(r["query"]) if r["query"] else []
            op = option_profile(q, qt) if r["query"] else {}
            info = r["info"] or ""
            items = [x for x in re.split(r"\n+|;\s+|(?<=\.)\s+(?=[A-Z0-9(])", info) if x.strip()]
            pre.append({"question_id": q.qid, "subject": subj[q.qid], "effort": e, "finish_reason": r["finish_reason"], "fallback": r["fallback"],
                        "information_needed": info, "search_query": r["query"], "query_used": r["query_used"], "academic_field": r["field"],
                        "recommended_method": r["method_norm"], "recommended_raw": r["method"], "info_items": len(items),
                        "query_tokens": len(qt), **{k: v for k, v in op.items() if k != "option_distinct_coverage"},
                        "option_distinct_coverage": op.get("option_distinct_coverage"),
                        "targeted_option": (max(op["option_distinct_coverage"], key=op["option_distinct_coverage"].get)
                                            if op and op["option_distinct_coverage"] and max(op["option_distinct_coverage"].values()) >= 0.5
                                            and sorted(op["option_distinct_coverage"].values())[-2] < 0.25 else ""),
                        "gold": q.gold, "completion_tokens": u.get("completion_tokens"), "reasoning_tokens": (u.get("completion_tokens_details") or {}).get("reasoning_tokens"),
                        "reasoning_chars": len(c.get("reasoning") or ""), "latency_s": c.get("latency_s")})
    with open(DST / "pre_retrieval_analysis.jsonl", "w", encoding="utf-8") as f:
        for r in pre:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    wcsv(DST / "generated_queries.csv", [{k: r[k] for k in ("question_id", "subject", "effort", "fallback", "search_query", "academic_field", "recommended_method",
                                                            "info_items", "option_token_share", "targeted_option", "gold")} for r in [{"option_token_share": None, **x} for x in pre]])
    P = {(r["question_id"], r["effort"]): r for r in pre}
    # ── 검색 비교 ──
    rc, ev = [], []
    for q in ext:
        k = q.qid
        e_ = reg.get(k, {})
        groups = e_.get("full_groups", []) if "v1" in (e_.get("full_groups_corpora") or ["v1"]) else []
        partial = set(e_.get("partial", []))
        allev = {x for g in groups for x in g}
        base5 = top(k, "control", "dense")
        for e, m in conds:
            t5 = top(k, e, m)
            t50 = top(k, e, m, n=50)
            src = Counter(meta("v1", i).get("source_id") for i in t5)
            dm = sum(meta("v1", i).get("domain") == DOM.get(subj[k]) for i in t5)
            v2b = top(k, e, m, corpus="v2b")
            rc.append({"question_id": k, "subject": subj[k], "effort": e, "method": m, "top5": t5, "titles": [meta("v1", i).get("title") for i in t5],
                       "overlap_with_control_dense": len(set(t5) & set(base5)), "overlap_with_control_b3": len(set(t5) & set(top(k, "control", "bm25_b3"))),
                       "distinct_sources": len(src), "max_same_source": max(src.values()) if src else 0, "monopoly_ge4": (max(src.values()) if src else 0) >= 4,
                       "domain_match": dm, "v2b_top5": v2b, "v2b_conan": sum(meta("v2b", i).get("source_id") in V2B_ONLY for i in v2b)})
            if groups or partial:
                first = next((i + 1 for i, x in enumerate(t50) if x in allev), None)
                gcov = [any(x in t5 for x in g) for g in groups]
                ev.append({"question_id": k, "effort": e, "method": m, "level": "FULL" if groups else "PARTIAL_ONLY",
                           "hit5": any(gcov) if groups else None, "recall5": round(sum(gcov) / len(groups), 3) if groups else None,
                           "first_evidence_rank": first, "partial_hit5": bool(partial & set(t5)) if partial else None,
                           "control_dense_evidence_lost": [x for x in (allev | partial) if x in base5 and x not in t5],
                           "evidence_ranks": {x: (t50.index(x) + 1 if x in t50 else None) for x in sorted(allev | partial)}})
    wcsv(DST / "retrieval_comparison.csv", rc)
    wcsv(DST / "evidence_coverage.csv", ev)
    RC = {(r["question_id"], r["effort"], r["method"]): r for r in rc}
    EV = {(r["question_id"], r["effort"], r["method"]): r for r in ev}
    # ── 정확도·추천 방식 ──
    def acc_of(sel):
        return sum(A[x]["correct"] for x in sel), len(sel)

    acc = []
    for e, m in conds:
        rs = [A[(q.qid, e, m)] for q in ext]
        row = {"condition": f"{e}:{m}", "correct": sum(r["correct"] for r in rs), "n": len(rs)}
        for s in DOM:
            row[s] = sum(A[(q.qid, e, m)]["correct"] for q in ext if subj[q.qid] == s)
        row.update({"answer_r1_length": sum(r["r1_finish"] == "length" for r in rs), "answer_calls": sum(r["n_calls"] for r in rs),
                    "answer_completion_tokens": sum(r["completion_tokens"] for r in rs), "answer_reasoning_tokens": sum(r["reasoning_tokens"] for r in rs),
                    "answer_prompt_tokens": sum(r["prompt_tokens"] for r in rs), "extraction_failed": [r["question_id"] for r in rs if r["pred"] is None and not r["errors"]],
                    "api_failed": [r["question_id"] for r in rs if r["pred"] is None and r["errors"]]})
        if e != "control":
            pa = [P[(q.qid, e)] for q in ext]
            row.update({"pre_calls": len(pa), "pre_completion_tokens": sum(p["completion_tokens"] or 0 for p in pa),
                        "pre_reasoning_tokens": sum(p["reasoning_tokens"] or 0 for p in pa), "pre_fallback": sum(bool(p["fallback"]) for p in pa),
                        "total_calls": len(pa) + row["answer_calls"], "total_completion_tokens": sum(p["completion_tokens"] or 0 for p in pa) + row["answer_completion_tokens"],
                        "new_answer_calls": sum(r["n_calls"] for r in rs if r.get("new_call")), "reused_or_shared": sum(not r.get("new_call") for r in rs)})
        acc.append(row)
    sel_rows, sel_acc = [], {}
    for e in EFFORTS:
        picks = []
        for q in ext:
            p = P[(q.qid, e)]
            rec = p["recommended_method"]
            chosen = "dense" if rec == "Dense" else ("bm25_b3" if rec == "BM25" else None)
            d, b = A[(q.qid, e, "dense")], A[(q.qid, e, "bm25_b3")]
            ed, eb = EV.get((q.qid, e, "dense")), EV.get((q.qid, e, "bm25_b3"))
            def evs(x):
                if not x:
                    return None
                return (x["recall5"] if x["level"] == "FULL" else (1 if x["partial_hit5"] else 0))
            better_ans = "same" if d["correct"] == b["correct"] else ("dense" if d["correct"] else "bm25_b3")
            sd, sb = evs(ed), evs(eb)
            better_ev = None if sd is None else ("same" if sd == sb else ("dense" if sd > sb else "bm25_b3"))
            fb_chosen = chosen or "dense"
            picks.append(A[(q.qid, e, fb_chosen)])
            sel_rows.append({"question_id": q.qid, "subject": subj[q.qid], "effort": e, "fallback": p["fallback"], "recommended": rec,
                             "dense_state": "O" if d["correct"] else "X", "bm25_state": "O" if b["correct"] else "X", "better_by_answer": better_ans,
                             "dense_evidence": sd, "bm25_evidence": sb, "better_by_evidence": better_ev,
                             "dense_domain_match": RC[(q.qid, e, "dense")]["domain_match"], "bm25_domain_match": RC[(q.qid, e, "bm25_b3")]["domain_match"],
                             "recommendation_vs_answer": ("no_recommendation" if not chosen else ("tie" if better_ans == "same" else ("right" if better_ans == chosen else "wrong")))})
        sel_acc[e] = {"correct": sum(x["correct"] for x in picks), "n": len(picks), "no_recommendation_used_dense": sum(1 for q in ext if not P[(q.qid, e)]["recommended_method"]),
                      "recommendation_counts": dict(Counter(P[(q.qid, e)]["recommended_method"] for q in ext)),
                      "vs_answer": dict(Counter(r["recommendation_vs_answer"] for r in sel_rows if r["effort"] == e)),
                      "oracle_best_of_two": sum(A[(q.qid, e, "dense")]["correct"] or A[(q.qid, e, "bm25_b3")]["correct"] for q in ext)}
    wcsv(DST / "retrieval_method_selection.csv", sel_rows)
    wcsv(DST / "accuracy.csv", acc)
    # ── 문항별 ──
    pq = []
    for q in ext:
        row = {"question_id": q.qid, "subject": subj[q.qid], "gold": q.gold, "corpus_gap_2b1": q.qid in CG}
        for e, m in conds:
            r = A[(q.qid, e, m)]
            row[f"{e}:{m}"] = ("O" if r["correct"] else ("F" if r["pred"] is None else "X")) + f":{r['pred']}"
        for e in EFFORTS:
            p = P[(q.qid, e)]
            row[f"{e}_query"] = p["search_query"] or f"(대체:{p['fallback']})"
            row[f"{e}_field"] = p["academic_field"]
            row[f"{e}_method"] = p["recommended_method"]
            row[f"{e}_targeted_option"] = p["targeted_option"]
        pq.append(row)
    wcsv(DST / "per_question.csv", pq)
    # ── 전이 ──
    trs = {}
    for (ea, ma), (eb, mb) in [(("control", "dense"), ("none", "dense")), (("control", "dense"), ("low", "dense")), (("control", "bm25_b3"), ("none", "bm25_b3")),
                               (("control", "bm25_b3"), ("low", "bm25_b3")), (("none", "dense"), ("low", "dense")), (("none", "bm25_b3"), ("low", "bm25_b3"))]:
        ox = [q.qid for q in ext if A[(q.qid, ea, ma)]["correct"] and not A[(q.qid, eb, mb)]["correct"]]
        xo = [q.qid for q in ext if not A[(q.qid, ea, ma)]["correct"] and A[(q.qid, eb, mb)]["correct"]]
        trs[f"{ea}:{ma}→{eb}:{mb}"] = {"O→X": ox, "X→O": xo, "net": len(xo) - len(ox)}
    # ── 집계 ──
    def agg_ev(e, m):
        rs = [x for x in ev if x["effort"] == e and x["method"] == m]
        f = [x for x in rs if x["level"] == "FULL"]
        pa = [x for x in rs if x["partial_hit5"] is not None]
        return {"n_full": len(f), "hit5": sum(bool(x["hit5"]) for x in f), "mrr50": round(float(np.mean([(1 / x["first_evidence_rank"]) if x["first_evidence_rank"] else 0 for x in f])), 3) if f else None,
                "n_partial": len(pa), "partial_hit5": sum(bool(x["partial_hit5"]) for x in pa), "control_dense_evidence_lost": sum(len(x["control_dense_evidence_lost"]) for x in rs)}

    def agg_rc(e, m):
        rs = [x for x in rc if x["effort"] == e and x["method"] == m]
        return {"monopoly_ge4": sum(x["monopoly_ge4"] for x in rs), "distinct_sources": round(float(np.mean([x["distinct_sources"] for x in rs])), 2),
                "domain_match": round(sum(x["domain_match"] for x in rs) / (5 * len(rs)), 3), "v2b_conan_questions": sum(x["v2b_conan"] > 0 for x in rs),
                "v2b_conan_slots": sum(x["v2b_conan"] for x in rs), "v2b_conan_law": sum(x["v2b_conan"] > 0 for x in rs if x["subject"] == "law"),
                "v2b_conan_nonlaw": sum(x["v2b_conan"] > 0 for x in rs if x["subject"] != "law")}

    stats = {"answer_run": str(ad.relative_to(ROOT)), "accuracy": acc, "transitions": trs, "method_selection": sel_acc,
             "evidence": {f"{e}:{m}": agg_ev(e, m) for e, m in conds}, "retrieval": {f"{e}:{m}": agg_rc(e, m) for e, m in conds},
             "pre_analysis": {e: {"fallback": dict(Counter(P[(q.qid, e)]["fallback"] for q in ext)),
                                  "completion_tokens": sum(P[(q.qid, e)]["completion_tokens"] or 0 for q in ext),
                                  "reasoning_tokens": sum(P[(q.qid, e)]["reasoning_tokens"] or 0 for q in ext),
                                  "targeted_option": sum(bool(P[(q.qid, e)]["targeted_option"]) for q in ext),
                                  "targeted_gold": sum(P[(q.qid, e)]["targeted_option"] == q.gold for q in ext if P[(q.qid, e)]["targeted_option"]),
                                  "mean_option_token_share": round(float(np.mean([P[(q.qid, e)]["option_token_share"] for q in ext if P[(q.qid, e)]["search_query"]])), 3),
                                  "mean_info_items": round(float(np.mean([P[(q.qid, e)]["info_items"] for q in ext if P[(q.qid, e)]["search_query"]])), 2),
                                  "mean_query_tokens": round(float(np.mean([P[(q.qid, e)]["query_tokens"] for q in ext if P[(q.qid, e)]["search_query"]])), 1)}
                             for e in EFFORTS}}
    (DST / "stats.json").write_text(json.dumps(stats, ensure_ascii=False, indent=1), encoding="utf-8")
    (DST / "config.json").write_text(json.dumps({
        "experiment": "2-C-1 Raw Pre-Retrieval Reasoning", "date": "2026-11-27", "questions": "외부 88문항 (이화 47은 2-B-3-B Q1 Hybrid 46/47 유지)", "corpus": "v1 chroma_db (v2-b는 검색 진단만)",
        "pre_prompt": PROMPT_TEMPLATE, "format_note": FORMAT_NOTE, "pre_params": {e: {**GEN, "reasoning_effort": e} for e in EFFORTS}, "pre_system_message": None,
        "fallback": "분석 한도 도달·질의 파싱 실패 → Q1(질문 + 전체 선택지). Dense는 저장 Q1 벡터, BM25는 Q1 B3 (= 대조군 검색)",
        "retrieval": "Dense = 생성 질의 임베딩(solar-embedding-2-query) exact cosine, BM25 B3 = 2-B-3-B와 같은 토큰화·중복 제거·k1 1.2·b 0.75, Top-5",
        "answer": "B-low, Baseline 외부 프롬프트(원문 질문 + 전체 선택지 + Top-5), 분석 내용 미포함", "control": {
            "dense": "v1 Dense B-low 기존 결과 (runs/20261126-235150_ef_expB_low_lenonly; Baseline 실행 질의 벡터 입력)", "bm25_b3": "2-B-3-C v1 bm25_b3"},
        "embedding_usage": json.loads((RUNS / "embed_usage.json").read_text(encoding="utf-8")),
        "answer_run_config": json.loads((ad / "config.json").read_text(encoding="utf-8"))}, ensure_ascii=False, indent=1), encoding="utf-8")
    for r in acc:
        print(r)
    print(json.dumps(sel_acc, ensure_ascii=False))
    print(json.dumps(stats["evidence"], ensure_ascii=False))
    print(json.dumps(stats["retrieval"], ensure_ascii=False))
    print(json.dumps(stats["pre_analysis"], ensure_ascii=False))
    print(json.dumps(trs, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
