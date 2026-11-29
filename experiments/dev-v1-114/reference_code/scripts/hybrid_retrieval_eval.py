"""실험 2-B-3 1단계: Dense / BM25 / Hybrid(RRF) 검색 품질 비교 (Dev v1 135문항, v1·v2-a·v2-b). LLM·API 0회.

    python scripts/hybrid_retrieval_eval.py run        # 검색 실행·저장 → results/exp2b3_bm25_hybrid_dev_v1/
    python scripts/hybrid_retrieval_eval.py screen     # 분석 대상 문항의 미판정 Top-5 청크 판정 자료 → records/exp2b3_20261127/screen.md
    python scripts/hybrid_retrieval_eval.py report     # 근거 등록부(records/exp2b3_20261127/evidence_registry.json)로 지표·CSV 작성

- Baseline 코드·DB는 바꾸지 않는다(읽기만). 질의 = Question.render()(질문 + 전체 선택지), 질의 벡터 = runs/corpus_compare_20261127/qvecs_dev_v1.npz.
- 라우팅은 Baseline 규칙 그대로(한글 OR 'Ewha' OR Dense 학칙 Top-1 cosine ≥ 0.50) — 검색 방식과 무관하게 같은 경로.
- Dense: exact cosine(ExactChromaIndex.top_k). BM25: Okapi BM25(Lucene 식 idf, k1=1.2, b=0.75), 이 파일의 자체 구현(numpy만).
- Hybrid: RRF(k=60), Dense Top-50 + BM25 Top-50, 동일 가중치, 후보에 없으면 그 항 0. 동점은 Dense 순위 → BM25 순위 → chunk ID.
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import shutil
import sys
import time
import unicodedata
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from rag import config, prompts  # noqa: E402
from rag.chroma_store import ExactChromaIndex  # noqa: E402
from rag.index import Chunk, Hit  # noqa: E402
from rag.parser import load_questions  # noqa: E402
from rag.pipelines.baseline_v0 import BaselineV0  # noqa: E402

DST = ROOT / "results/exp2b3_bm25_hybrid_dev_v1"
REC = ROOT / "records/exp2b3_20261127"
QVEC = ROOT / "runs/corpus_compare_20261127/qvecs_dev_v1.npz"
CORPORA = {"v1": ("chroma_db", "ext-d61ec9ca52"), "v2a": ("chroma_db_v2a", "ext-7f5a4fe828"), "v2b": ("chroma_db_v2b", "ext-cc66776e95")}
METHODS = ["dense", "bm25", "hybrid"]
K_CAND, K_FINAL, RRF_K = 50, 5, 60
K1, B = 1.2, 0.75
# Lucene EnglishAnalyzer 기본 불용어 33개
STOP = set("a an and are as at be but by for if in into is it no not of on or such that the their then there these they this to was "
           "will with".split())
WORD_RE = re.compile(r"[0-9a-z가-힣§]+(?:[-'.][0-9a-z가-힣]+)*")
HANGUL_RUN = re.compile(r"[가-힣]+")
DIGIT_RUN = re.compile(r"[0-9]+")
TOKENIZER_DOC = {
    "normalize": "NFKC, 소문자, 굽은 따옴표→', 영어 소유격 's 제거",
    "word": "정규식 [0-9a-z가-힣§]+([-'.][0-9a-z가-힣]+)* (하이픈·마침표·아포스트로피로 이어진 표기 유지: 'one-trial', 'u.s', '801')",
    "english": "단어 전체 + 하이픈·마침표로 나뉜 부분도 함께 색인, Lucene 기본 불용어 33개 제거, 1글자 영문자 제거(숫자는 유지), "
               "S-stemmer(Harman 1991: ies→y, es→e(aes·ees·oes 제외), s→''(us·ss 제외), 4글자 이상)만 적용 — 고유명사·전문용어 보존",
    "korean": "한글 연속 구간 → 음절 2-gram(1음절이면 1-gram), 숫자 구간 별도 토큰, 한글+숫자 혼합어('제28조')는 단어 전체도 토큰",
    "symbols": "§ 유지, 그 밖의 기호 제거",
}


def s_stem(w: str) -> str:
    if len(w) < 4 or not w.isalpha():
        return w
    if w.endswith("ies") and not w.endswith(("eies", "aies")):
        return w[:-3] + "y"
    if w.endswith("es") and not w.endswith(("aes", "ees", "oes")):
        return w[:-1]
    if w.endswith("s") and not w.endswith(("us", "ss")):
        return w[:-1]
    return w


def tokenize(text: str) -> list[str]:
    t = unicodedata.normalize("NFKC", text).lower().replace("’", "'").replace("‘", "'")
    out = []
    for w in WORD_RE.findall(t):
        w = re.sub(r"'s$", "", w).strip("'.-")
        if not w:
            continue
        if HANGUL_RUN.search(w):
            for run in HANGUL_RUN.findall(w):
                out.extend([run] if len(run) == 1 else [run[i:i + 2] for i in range(len(run) - 1)])
            out.extend(DIGIT_RUN.findall(w))
            if DIGIT_RUN.search(w):
                out.append(w)
            continue
        parts = [w] + ([p for p in re.split(r"[-'.]", w) if p] if re.search(r"[-'.]", w) else [])
        for p in parts:
            if p in STOP or (len(p) == 1 and p.isalpha()):
                continue
            out.append(s_stem(p))
    return out


class BM25:
    def __init__(self, docs: list[str]):
        t0 = time.time()
        self.vocab: dict[str, int] = {}
        rows_t, rows_d, rows_f, dl = [], [], [], []
        for d, text in enumerate(docs):
            c = Counter(tokenize(text))
            dl.append(sum(c.values()))
            for w, f in c.items():
                rows_t.append(self.vocab.setdefault(w, len(self.vocab)))
                rows_d.append(d)
                rows_f.append(f)
        n, dl = len(docs), np.asarray(dl, dtype=np.float64)
        t, d, f = np.asarray(rows_t), np.asarray(rows_d), np.asarray(rows_f, dtype=np.float64)
        o = np.argsort(t, kind="stable")
        t, d, f = t[o], d[o], f[o]
        df = np.bincount(t, minlength=len(self.vocab))
        idf = np.log(1 + (n - df + 0.5) / (df + 0.5))
        avgdl = dl.mean()
        self.w = idf[t] * f * (K1 + 1) / (f + K1 * (1 - B + B * dl[d] / avgdl))
        self.d = d
        self.off = np.concatenate([[0], np.cumsum(df)])
        self.n, self.avgdl, self.build_s = n, float(avgdl), round(time.time() - t0, 2)

    def top_k(self, query: str, k: int) -> list[tuple[int, float]]:
        s = np.zeros(self.n)
        for w, c in Counter(tokenize(query)).items():
            i = self.vocab.get(w)
            if i is not None:
                a, b = self.off[i], self.off[i + 1]
                s[self.d[a:b]] += c * self.w[a:b]
        idx = np.argsort(-s, kind="stable")[:k]
        return [(int(i), float(s[i])) for i in idx if s[i] > 0]


def rrf(dense, bm25, k):
    rd = {i: r for r, (i, _) in enumerate(dense, 1)}
    rb = {i: r for r, (i, _) in enumerate(bm25, 1)}
    sc = {i: (1 / (RRF_K + rd[i]) if i in rd else 0) + (1 / (RRF_K + rb[i]) if i in rb else 0) for i in set(rd) | set(rb)}
    order = sorted(sc, key=lambda i: (-sc[i], rd.get(i, 10 ** 6), rb.get(i, 10 ** 6), i))
    return [(i, sc[i], rd.get(i), rb.get(i)) for i in order[:k]]


def load_indexes():
    ix = {"ewha": ExactChromaIndex(config.EWHA_COLLECTION, ROOT / "chroma_db")}
    for c, (p, _) in CORPORA.items():
        ix[c] = ExactChromaIndex(config.EXT_COLLECTION, ROOT / p)
    return ix


def cmd_run(a) -> int:
    qs = load_questions(ROOT / "data/dev/dev_all.csv")
    z = np.load(QVEC, allow_pickle=True)
    vec = {str(k): v for k, v in zip(z["qids"], z["vecs"])}
    ix = load_indexes()
    bm = {}
    for name, x in ix.items():
        bm[name] = BM25(x.docs)
        print(f"BM25 {name}: 문서 {bm[name].n}, 어휘 {len(bm[name].vocab)}, avgdl {bm[name].avgdl:.1f}, 구축 {bm[name].build_s}s", flush=True)
    if DST.exists():
        shutil.rmtree(DST)
    (DST / "query_embeddings").mkdir(parents=True)
    shutil.copy2(QVEC, DST / "query_embeddings" / "qvecs_dev_v1.npz")
    prep = json.loads((ROOT / "runs/corpus_compare_20261127/prepare.json").read_text(encoding="utf-8"))
    (DST / "query_embeddings" / "README.json").write_text(json.dumps({
        "file": "qvecs_dev_v1.npz (qids, vecs float32 4096)", "model": config.EMBED_QUERY_MODEL, "query": "Question.render()",
        "source": "130문항 = records/chroma_check/qvecs_dev_all.npz(Dev v0, 질의 텍스트 동일), 5문항 = 2026-11-27 새 임베딩",
        "embedded_now": prep["embedded_now"], "vs_baseline_run": f"Baseline 실행 질의 벡터 미저장 → 이 벡터로 만든 v1 Dense 입력은 "
        f"{prep['v1_messages_identical_to_baseline_run']}/135만 Baseline 실행과 같음", "mismatch": prep["mismatch"]},
        ensure_ascii=False, indent=1), encoding="utf-8")
    texts, timing = {}, {f"{m}_{c}": [] for c in ["ewha", *CORPORA] for m in METHODS}
    rows = []

    def entry(name, i, score, rank, extra=None):
        x = ix[name]
        cid = x.ids[i]
        m = x.metas[i] or {}
        texts.setdefault(f"{name}|{cid}", x.docs[i])
        e = {"rank": rank, "id": cid, "score": round(score, 6),
             "source_id": "ewha.pdf" if name == "ewha" else m.get("source_id"),
             "title": (f"이화여자대학교 학칙 p.{json.loads(m['chunk_json'])['page_start']}-{json.loads(m['chunk_json'])['page_end']}"
                       if name == "ewha" else m.get("title", "")),
             "domain": "ewha" if name == "ewha" else m.get("domain")}
        if extra:
            e.update(extra)
        return e

    for n, q in enumerate(qs, 1):
        query, v = q.render(), vec[q.qid]
        res = {}
        for name in ["ewha", *CORPORA]:
            t0 = time.perf_counter(); d = ix[name].top_k(v, K_CAND); t1 = time.perf_counter()
            b = bm[name].top_k(query, K_CAND); t2 = time.perf_counter()
            h = rrf(d, b, K_CAND); t3 = time.perf_counter()
            timing[f"dense_{name}"].append(t1 - t0); timing[f"bm25_{name}"].append(t2 - t1)
            timing[f"hybrid_{name}"].append((t1 - t0) + (t2 - t1) + (t3 - t2))
            res[name] = {"dense": [entry(name, i, s, r) for r, (i, s) in enumerate(d, 1)],
                         "bm25": [entry(name, i, s, r) for r, (i, s) in enumerate(b, 1)],
                         "hybrid": [entry(name, i, s, r, {"dense_rank": rd, "bm25_rank": rb}) for r, (i, s, rd, rb) in enumerate(h, 1)]}
        ewha_dense_hits = [Hit(Chunk(**json.loads(ix["ewha"].metas[ix["ewha"].ids.index(e["id"])]["chunk_json"])), e["score"], e["rank"])
                           for e in res["ewha"]["dense"][:K_FINAL]]
        route, why = BaselineV0.route(query, ewha_dense_hits)
        rows.append({"question_id": q.qid, "route": route, "route_reason": why, "results": res})
        if n % 27 == 0:
            print(f"[{n}/{len(qs)}]", flush=True)
    with open(DST / "retrieval_results.jsonl", "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    with open(DST / "chunk_texts.jsonl", "w", encoding="utf-8") as f:
        for k, t in sorted(texts.items()):
            db, cid = k.split("|", 1)
            f.write(json.dumps({"db": db, "id": cid, "text": t}, ensure_ascii=False) + "\n")
    tm = {k: {"mean_ms": round(1000 * float(np.mean(v)), 2), "total_s": round(float(np.sum(v)), 3)} for k, v in timing.items()}
    cfg = {"experiment": "2-B-3 BM25 & Hybrid Retrieval — 1단계 검색 품질 (LLM 미실행)", "date": "2026-11-27",
           "corpora": {c: {"db": p, "corpus_version": v, "chunks": ix[c].count()} for c, (p, v) in CORPORA.items()},
           "ewha": {"db": "chroma_db", "collection": config.EWHA_COLLECTION, "chunks": ix["ewha"].count(), "note": "코퍼스 버전과 무관, 1회만 실행"},
           "query": "Question.render() (질문 + 전체 선택지) — Baseline과 같음", "query_vectors": "query_embeddings/",
           "routing": "Baseline 규칙(한글 OR 'Ewha' OR Dense 학칙 Top-1 ≥ 0.50), 모든 검색 방식에 같은 경로 적용",
           "dense": "exact cosine (ExactChromaIndex.top_k), 저장 벡터 그대로(자체 정규화 없음)",
           "bm25": {"implementation": "scripts/hybrid_retrieval_eval.py BM25 (numpy, 외부 라이브러리 없음)", "variant": "Okapi BM25, Lucene idf = ln(1 + (N − df + 0.5)/(df + 0.5))",
                    "k1": K1, "b": B, "query_tf": "질의 토큰 반복 횟수만큼 합산", "field": "chunk 본문만(제목 제외)", "tokenizer": TOKENIZER_DOC,
                    "index": {k: {"docs": v.n, "vocab": len(v.vocab), "avgdl": round(v.avgdl, 2), "build_s": v.build_s} for k, v in bm.items()}},
           "hybrid": {"method": "RRF", "k": RRF_K, "candidates": f"Dense Top-{K_CAND} + BM25 Top-{K_CAND}", "weights": "동일",
                      "missing": "후보에 없으면 그 항 0", "tie_break": "Dense 순위 → BM25 순위 → 인덱스(ID 정렬) 순"},
           "final_top_k": K_FINAL, "candidates_saved": K_CAND, "timing_per_query": tm,
           "not_applied": "질문 재구성·분해·추가 검색·Voting·Strict·문서별 개수 제한·MMR·근거 유형 검색"}
    (DST / "config.json").write_text(json.dumps(cfg, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(tm))
    return 0


# ───────────────────────── 분석 ─────────────────────────
DOM = {"law": "Law", "psychology": "Psychology", "business": "Business/Accounting", "philosophy": "Philosophy", "history": "History/Anthropology"}
V2B_ONLY = {"us-constitution-annotated-2022", "nara-constitution-transcript"}
RG = ["E-014", "E-017", "S-019", "M-LAW-01715"]
CG = json.loads((ROOT / "results/corpus_eval_v1_v2a_v2b_dev_v1/config.json").read_text(encoding="utf-8"))["corpus_gap_questions"] \
    if (ROOT / "results/corpus_eval_v1_v2a_v2b_dev_v1/config.json").exists() else []
DISPLACED = ["S-021", "M-LAW-01597", "M-PHI-11270", "M-LAW-00963"]          # Corpus Expansion Evaluation: CONAN이 관련 자료를 밀어낸 문항
ORACLE = ["S-010", "M-LAW-01484"]                                            # Oracle 실험의 검증 근거 문항(RG 외)


def cnum(cid):
    m = re.search(r"c(\d+)$", cid)
    return int(m.group(1)) if m else None


def load_rows():
    return {json.loads(l)["question_id"]: json.loads(l) for l in (DST / "retrieval_results.jsonl").read_text(encoding="utf-8").splitlines()}


def subjects():
    qs = load_questions(ROOT / "data/dev/dev_all.csv")
    base = {json.loads(l)["question_id"]: json.loads(l) for l in
            (ROOT / "runs/20261126-135621_baseline_v0_dev_v1/results.jsonl").read_text(encoding="utf-8").splitlines()}
    return qs, {q.qid: ("ewha" if base[q.qid]["domain"] == "ewha" else q.meta.get("subject")) for q in qs}


def top(row, corpus, method, k=K_FINAL):
    db = "ewha" if row["route"] == "ewha" else corpus
    return row["results"][db][method][:k]


def targets(rows, subj):
    mono = []
    for k, r in rows.items():
        if r["route"] != "external":
            continue
        for c in ("v2a", "v2b"):
            t = top(r, c, "dense")
            cnt = Counter(x["source_id"] for x in t)
            s, n = cnt.most_common(1)[0]
            if n >= 4 and s not in {x["source_id"] for x in top(r, "v1", "dense")}:
                mono.append(k)
    conan = [k for k, r in rows.items() if r["route"] == "external" and any(x["source_id"] in V2B_ONLY for x in top(r, "v2b", "dense"))]
    t = {}
    for name, lst in [("retrieval_gap", RG), ("corpus_gap", CG), ("displaced", DISPLACED), ("new_source_monopoly", sorted(set(mono))),
                      ("conan_interference", conan), ("oracle_evidence", ORACLE)]:
        for k in lst:
            t.setdefault(k, []).append(name)
    return t


def cmd_screen(a) -> int:
    rows = load_rows()
    qs, subj = subjects()
    Q = {q.qid: q for q in qs}
    T = targets(rows, subj)
    REC.mkdir(parents=True, exist_ok=True)
    reg = json.loads((REC / "evidence_registry.json").read_text(encoding="utf-8")) if (REC / "evidence_registry.json").exists() else {}
    J = json.loads((ROOT / "records/coverage_audit_20261127/judgments.json").read_text(encoding="utf-8"))
    tx = {(json.loads(l)["db"], json.loads(l)["id"]): json.loads(l)["text"] for l in (DST / "chunk_texts.jsonl").read_text(encoding="utf-8").splitlines()}
    out = [f"# 2-B-3 판정 자료: 분석 대상 {len(T)}문항, 9개 조합 Top-5 중 근거 등록부에 없는 청크\n"]
    for k in sorted(T):
        r = rows[k]
        known = {x for g in reg.get(k, {}).get("full_groups", []) for x in g} | set(reg.get(k, {}).get("partial", [])) | set(reg.get(k, {}).get("not_evidence", []))
        seen, chunks = set(), []
        for c in CORPORA:
            for m in METHODS:
                for x in top(r, c, m):
                    if x["id"] not in known and x["id"] not in seen:
                        seen.add(x["id"]); chunks.append((c, m, x))
        out.append(f"\n## {k} ({subj[k]}) {T[k]} gold {Q[k].gold}")
        out.append(Q[k].render()[:1500])
        if k in J:
            out.append(f"필요 정보: {J[k]['required_information']} / 부족: {J[k]['missing_information']}")
        for c, m, x in chunks:
            db = "ewha" if r["route"] == "ewha" else c
            out.append(f"\n--- {x['id']} [{x.get('domain')}] {x['title']} (첫 등장 {c}/{m} r{x['rank']})\n{tx[(db, x['id'])][:900]}")
    (REC / "screen.md").write_text("\n".join(out), encoding="utf-8")
    print(f"{len(T)}문항, screen.md {sum(len(x) for x in out)}자")
    return 0


def wcsv(p, rows):
    cols = list(rows[0].keys())
    for r in rows:
        for c in r:
            if c not in cols:
                cols.append(c)
    with open(p, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for r in rows:
            w.writerow({k: (json.dumps(v, ensure_ascii=False) if isinstance(v, (list, dict)) else v) for k, v in r.items()})


def conc(t, subj_k, v1_sources):
    src = Counter(x["source_id"] for x in t)
    nums = {(x["source_id"], cnum(x["id"])) for x in t}
    adj = sum(1 for x in t if (x["source_id"], (cnum(x["id"]) or -9) - 1) in nums or (x["source_id"], (cnum(x["id"]) or -9) + 1) in nums)
    dm = DOM.get(subj_k)
    return {"distinct_sources": len(src), "max_same_source": max(src.values()) if src else 0, "top_source": src.most_common(1)[0][0] if src else "",
            "monopoly_ge4": (max(src.values()) if src else 0) >= 4, "adjacent_chunks": adj,
            "conan_nara": sum(x["source_id"] in V2B_ONLY for x in t),
            "new_source": sum(x["source_id"] not in v1_sources and x["source_id"] != "ewha.pdf" for x in t),
            "domain_match": sum(x.get("domain") == dm for x in t) if dm else None}


def cmd_report(a) -> int:
    rows = load_rows()
    qs, subj = subjects()
    T = targets(rows, subj)
    reg = json.loads((REC / "evidence_registry.json").read_text(encoding="utf-8"))
    ix_v1_sources = {(m or {}).get("source_id") for m in ExactChromaIndex(config.EXT_COLLECTION, ROOT / "chroma_db").metas}
    combos = [(c, m) for c in CORPORA for m in METHODS]
    # ── 기존 LLM 입력과의 동일성 (2단계 재사용 가능 수) ──
    pool = {}
    for p in ["runs/20261126-135621_baseline_v0_dev_v1/calls.jsonl", "runs/corpus_compare_20261127/20261127-033708_v2a/calls.jsonl",
              "runs/corpus_compare_20261127/20261127-035108_v2b/calls.jsonl"]:
        for l in (ROOT / p).read_text(encoding="utf-8").splitlines():
            d = json.loads(l)
            if d.get("call_index", 1) == 1 and d.get("round", 1) == 1:
                pool.setdefault(d["question_id"], set()).add(json.dumps(d["messages"], ensure_ascii=False))
    Q = {q.qid: q for q in qs}
    tx = {(json.loads(l)["db"], json.loads(l)["id"]): json.loads(l)["text"] for l in (DST / "chunk_texts.jsonl").read_text(encoding="utf-8").splitlines()}
    ewx = ExactChromaIndex(config.EWHA_COLLECTION, ROOT / "chroma_db")
    ewmeta = dict(zip(ewx.ids, ewx.metas))

    def messages(k, c, m):
        r, q = rows[k], Q[k]
        t = top(r, c, m)
        if r["route"] == "ewha":
            hits = [Hit(Chunk(**json.loads(ewmeta[x["id"]]["chunk_json"])), x["score"], x["rank"]) for x in t]
            return [{"role": "system", "content": prompts.SYSTEM_RAG}, {"role": "user", "content": prompts.user_rag(q, hits)}]
        ps = [{"id": x["id"], "title": x["title"], "text": tx[(c, x["id"])], "score": x["score"]} for x in t]
        return [{"role": "system", "content": prompts.SYSTEM_RAG_EXT}, {"role": "user", "content": prompts.user_rag_ext(q, ps)}]

    # ── 문항 × 조합 ──
    per, conc_rows, reuse = [], [], {f"{c}_{m}": [] for c, m in combos}
    msg_keys = {}
    for q in qs:
        k, r = q.qid, rows[q.qid]
        row = {"question_id": k, "subject": subj[k], "route": r["route"], "analysis_target": T.get(k, [])}
        for c, m in combos:
            t = top(r, c, m)
            row[f"{c}_{m}_ids"] = [x["id"] for x in t]
            cc = conc(t, subj[k], ix_v1_sources)
            conc_rows.append({"question_id": k, "subject": subj[k], "route": r["route"], "corpus": c, "method": m, **cc,
                              "top5_sources": [x["source_id"] for x in t]})
            mk = json.dumps(messages(k, c, m), ensure_ascii=False)
            msg_keys[(k, c, m)] = mk
            reuse[f"{c}_{m}"].append(mk in pool.get(k, set()))
        per.append(row)
    # ── 근거 지표 ──
    ev_rows = []
    for k in sorted(reg):
        e = reg[k]
        if not e.get("full_groups") and not e.get("partial"):
            continue                                            # 근거 없음(미판정·부정 판정만) → 지표 계산 안 함
        for c, m in combos:
            groups = e.get("full_groups", []) if c in e.get("full_groups_corpora", list(CORPORA)) else []
            partial = set(e.get("partial", []))
            allev = {x for g in groups for x in g}
            r = rows[k]
            db = "ewha" if r["route"] == "ewha" else c
            ranking = r["results"][db][m]
            ids5 = [x["id"] for x in ranking[:K_FINAL]]
            ids50 = [x["id"] for x in ranking]
            v1d = [x["id"] for x in top(r, "v1", "dense")]
            first = next((i + 1 for i, x in enumerate(ids50) if x in allev), None)
            gcov = [any(x in ids5 for x in g) for g in groups]
            ev_rows.append({"question_id": k, "subject": subj[k], "target": T.get(k, []), "corpus": c, "method": m,
                            "evidence_level": "FULL" if groups else "PARTIAL_ONLY", "evidence_groups": groups, "partial_evidence": sorted(partial),
                            "hit5": (any(gcov) if groups else None), "recall5": (round(sum(gcov) / len(groups), 3) if groups else None),
                            "all_required5": (all(gcov) if groups else None), "mrr50": (round(1 / first, 4) if first else (0.0 if groups else None)),
                            "first_evidence_rank": first, "partial_hit5": (bool(partial & set(ids5)) if partial else None),
                            "evidence_ranks": {x: (ids50.index(x) + 1 if x in ids50 else None) for x in sorted(allev | partial)},
                            "v1_dense_evidence_kept": ([x for x in (allev | partial) if x in v1d and x in ids5]),
                            "v1_dense_evidence_lost": ([x for x in (allev | partial) if x in v1d and x not in ids5]),
                            "top5": ids5, "note": e.get("note", "")})
    # ── 집계 ──
    def agg_ev(sel):
        out = {}
        for c, m in combos:
            rs = [x for x in ev_rows if x["corpus"] == c and x["method"] == m and sel(x)]
            f = [x for x in rs if x["evidence_level"] == "FULL"]
            pa = [x for x in rs if x["partial_hit5"] is not None]
            out[f"{c}_{m}"] = {"n_full": len(f), "hit5": sum(x["hit5"] for x in f), "recall5_mean": round(float(np.mean([x["recall5"] for x in f])), 3) if f else None,
                               "all_required5": sum(x["all_required5"] for x in f), "mrr50_mean": round(float(np.mean([x["mrr50"] for x in f])), 3) if f else None,
                               "n_partial": len(pa), "partial_hit5": sum(x["partial_hit5"] for x in pa),
                               "v1_dense_evidence_lost": sum(len(x["v1_dense_evidence_lost"]) for x in rs),
                               "v1_dense_evidence_kept": sum(len(x["v1_dense_evidence_kept"]) for x in rs)}
        return out

    def agg_conc(sel):
        out = {}
        for c, m in combos:
            rs = [x for x in conc_rows if x["corpus"] == c and x["method"] == m and sel(x)]
            n = len(rs)
            if not n:
                continue
            out[f"{c}_{m}"] = {"n": n, "distinct_sources_mean": round(float(np.mean([x["distinct_sources"] for x in rs])), 2),
                               "max_same_source_mean": round(float(np.mean([x["max_same_source"] for x in rs])), 2),
                               "monopoly_ge4": sum(x["monopoly_ge4"] for x in rs),
                               "adjacent_chunk_ratio": round(sum(x["adjacent_chunks"] for x in rs) / (5 * n), 3),
                               "conan_nara_questions": sum(x["conan_nara"] > 0 for x in rs), "conan_nara_slots": sum(x["conan_nara"] for x in rs),
                               "new_source_questions": sum(x["new_source"] > 0 for x in rs), "new_source_slots": sum(x["new_source"] for x in rs),
                               "domain_match_ratio": (round(sum(x["domain_match"] for x in rs if x["domain_match"] is not None) /
                                                            (5 * sum(1 for x in rs if x["domain_match"] is not None)), 3)
                                                      if any(x["domain_match"] is not None for x in rs) else None)}
        return out

    ext = lambda x: x["route"] == "external"
    law = lambda x: x["route"] == "external" and x["subject"] == "law"
    nonlaw = lambda x: x["route"] == "external" and x["subject"] != "law"
    ewha_ = lambda x: x["route"] == "ewha" and x["corpus"] == "v1"
    # 방식 간 겹침 (외부 경로)
    overlap = {}
    for c in CORPORA:
        for a_, b_ in [("dense", "bm25"), ("dense", "hybrid"), ("bm25", "hybrid")]:
            ov = [len({x["id"] for x in top(rows[k], c, a_)} & {x["id"] for x in top(rows[k], c, b_)})
                  for k in rows if rows[k]["route"] == "external"]
            overlap[f"{c}:{a_}~{b_}"] = round(float(np.mean(ov)), 2)
    for a_, b_ in [("dense", "bm25"), ("dense", "hybrid"), ("bm25", "hybrid")]:
        ov = [len({x["id"] for x in rows[k]["results"]["ewha"][a_][:5]} & {x["id"] for x in rows[k]["results"]["ewha"][b_][:5]})
              for k in rows if rows[k]["route"] == "ewha"]
        overlap[f"ewha:{a_}~{b_}"] = round(float(np.mean(ov)), 2)
    # 문항별 검색 비교 (외부 경로 v1 Dense 대비)
    rc = []
    for q in qs:
        k, r = q.qid, rows[q.qid]
        base = [x["id"] for x in top(r, "v1", "dense")]
        row = {"question_id": k, "subject": subj[k], "route": r["route"], "target": T.get(k, [])}
        for c, m in combos:
            t = top(r, c, m)
            ids = [x["id"] for x in t]
            row[f"{c}_{m}_top5"] = [f"{x['id']}|{x['score']}" for x in t]
            row[f"{c}_{m}_titles"] = [x["title"] for x in t]
            row[f"{c}_{m}_vs_v1dense_overlap"] = len(set(ids) & set(base))
        rc.append(row)
    wcsv(DST / "retrieval_comparison.csv", rc)
    wcsv(DST / "evidence_coverage.csv", ev_rows)
    wcsv(DST / "document_concentration.csv", conc_rows)
    wcsv(DST / "per_question.csv", [{**p, **{f"{c}_{m}_llm_input_matches_existing": reuse[f"{c}_{m}"][i] for c, m in combos}} for i, p in enumerate(per)])
    lrow = [x for x in conc_rows if x["route"] == "external" and x["corpus"] == "v2b"]
    wcsv(DST / "legal_document_intrusion.csv", [{"question_id": x["question_id"], "subject": x["subject"], "law": x["subject"] == "law",
                                                 "method": x["method"], "conan_nara_in_top5": x["conan_nara"], "top5_sources": x["top5_sources"]} for x in lrow])
    cc = agg_conc(ext)
    corp = []
    for c, m in combos:
        f = agg_ev(lambda x: True)[f"{c}_{m}"]
        corp.append({"corpus": c, "method": m, **{f"ev_{k}": v for k, v in f.items()}, **{f"ext_{k}": v for k, v in cc[f"{c}_{m}"].items()},
                     "llm_input_matches_existing": sum(reuse[f"{c}_{m}"]), "llm_new_questions_needed": 135 - sum(reuse[f"{c}_{m}"])})
    wcsv(DST / "corpus_comparison.csv", corp)
    # 동일 입력 공유(조합 간)
    share = {}
    for q in qs:
        g = Counter(msg_keys[(q.qid, c, m)] for c, m in combos)
        share[q.qid] = len(g)
    stats = {"targets": T, "n_targets": len(T), "evidence_questions": sorted(reg),
             "evidence_all": agg_ev(lambda x: True), "evidence_retrieval_gap": agg_ev(lambda x: x["question_id"] in RG),
             "evidence_corpus_gap": agg_ev(lambda x: x["question_id"] in CG),
             "concentration_external": cc, "concentration_law": agg_conc(law), "concentration_nonlaw": agg_conc(nonlaw),
             "concentration_ewha": {m: agg_conc(lambda x, m=m: ewha_(x))[f"v1_{m}"] for m in METHODS},
             "method_overlap_mean_of5": overlap,
             "llm_input_matches_existing": {k: sum(v) for k, v in reuse.items()},
             "distinct_llm_inputs_per_question": {"mean": round(float(np.mean(list(share.values()))), 2), "total_unique_inputs": sum(share.values())},
             "timing": json.loads((DST / "config.json").read_text(encoding="utf-8"))["timing_per_query"]}
    (DST / "stats.json").write_text(json.dumps(stats, ensure_ascii=False, indent=1), encoding="utf-8")
    for k in ["evidence_all", "concentration_external", "llm_input_matches_existing", "method_overlap_mean_of5"]:
        print(k, json.dumps(stats[k], ensure_ascii=False))
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    for c in ("run", "screen", "report"):
        sp.add_parser(c)
    a = ap.parse_args()
    return {"run": cmd_run, "screen": cmd_screen, "report": cmd_report}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
