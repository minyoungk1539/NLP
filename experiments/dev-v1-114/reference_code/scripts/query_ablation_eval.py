"""실험 2-B-3-B: Query Ablation & Keyword Coverage-Aware Retrieval (Dev v1 135문항, v1·v2-a·v2-b) + 학칙 Q1 Hybrid LLM 평가.

    python scripts/query_ablation_eval.py embed        # Q2(질문 본문) 질의 임베딩 135개 (solar-embedding-2-query, 유료 소액)
    python scripts/query_ablation_eval.py run          # 검색 13개 방식 × (학칙 + 코퍼스 3개) → results/exp2b3b_query_coverage_dev_v1/
    python scripts/query_ablation_eval.py report       # 근거·집중·유형 분석 CSV·stats.json
    python scripts/query_ablation_eval.py ewha-llm     # 학칙 47문항 Q1 Hybrid B-low (동일 입력은 기존 응답 재사용)

- BM25·토큰화·RRF는 scripts/hybrid_retrieval_eval.py와 같다(k1 1.2, b 0.75, RRF k 60, 상위 50). Baseline 코드·DB는 읽기만.
- 라우팅은 Baseline 규칙(Q1 질의 기준) 그대로 — 질의 구성이 바뀌어도 경로는 같다.
- LLM 입력에는 언제나 질문 + 전체 선택지(Baseline 프롬프트)를 준다. 질의 구성은 검색에만 쓴다.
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
import unicodedata
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from rag import config, prompts  # noqa: E402
from rag.chroma_store import ExactChromaIndex  # noqa: E402
from rag.index import Chunk, Hit  # noqa: E402
from rag.parser import load_questions  # noqa: E402
from rag.pipelines.baseline_v0 import BaselineV0  # noqa: E402
from hybrid_retrieval_eval import (BM25, CORPORA, DOM, HANGUL_RUN, STOP, TOKENIZER_DOC, V2B_ONLY, WORD_RE, cnum, rrf,  # noqa: E402
                                   s_stem, tokenize)

DST = ROOT / "results/exp2b3b_query_coverage_dev_v1"
REC = ROOT / "records/exp2b3b_20261127"
RUNS = ROOT / "runs/exp2b3b_20261127"
Q1VEC = ROOT / "runs/corpus_compare_20261127/qvecs_dev_v1.npz"
Q2VEC = RUNS / "qvecs_q2_stem.npz"
PRIOR = ROOT / "results/exp2b3_bm25_hybrid_dev_v1"
REG = ROOT / "records/exp2b3_20261127/evidence_registry.json"
K_CAND, K_FINAL = 50, 5
DBS = ["ewha", *CORPORA]
# 한국어: 기존 불용어 목록이 없어 질문 상투어만 일반 목록으로 둔다(문항별 수동 선정 아님)
KO_STOP = set("다음 중 것 것은 것을 옳은 옳지 않은 아닌 무엇 무엇인가 경우 값 값은 값을 구하면 때 할 한 수 및 또는 등 대한 관한 있는 없는 "
              "있다 없다 해당 하는 되는 가장 모두 각 그 이 위 아래 고르면 고르시오 설명 설명으로 내용 내용으로 바르게 틀린 맞는 상수일 "
              "라 할때 하면 이다 있는가 무엇인가요 다만 의하여 한하여 위하여 대하여 관하여 따라 따른 않는 않은 있을 없을 자는".split())
JOSA = sorted("에서는 으로는 에게서 에서 으로 에게 께서 부터 까지 보다 처럼 만큼 이나 이란 이라 라는 하여 하고 하는 되는 된 한 을 를 은 는 이 "
              "가 의 에 와 과 도 만 로 나".split(), key=len, reverse=True)
ARTICLE_RE = re.compile(r"제\s*\d+\s*(?:조의\s*\d+|조|항|호|장|절)")
KEYWORD_DOC = {
    "source": "Q2(질문 본문만), 정답·근거 미참조, 문항별 수동 선정 없음",
    "english": "기존 tokenize와 같은 정규화(NFKC·소문자·소유격 제거·S-stemmer), Lucene 불용어 33개·1글자 영문자 제거. 하이픈·마침표로 이어진 "
               "표기는 단어 전체만 키워드로(부분은 넣지 않음 → 한 개념이 여러 키워드로 늘지 않게). 숫자 유지. 중복 제거",
    "korean": "한글 어절에서 조사·어미 접미사 1개(최장 일치, 남는 길이 ≥2일 때)를 떼고 2음절 이상만 키워드. 질문 상투어 목록(KO_STOP) 제거. "
              "'제N조/항/호' 조항 표기는 공백 제거해 키워드로 유지. 영문 변수가 섞인 어절('a회')은 제외. 숫자만 있는 토큰은 2자리 이상만. 음절 2-gram은 키워드로 쓰지 않음(과대 계산 방지)",
    "match": "영어 키워드 = 문서 토큰 집합(BM25 색인과 같은 토큰화)에 있으면 충족, 한국어·조항 키워드 = 공백 제거한 문서 본문에 부분 문자열로 있으면 충족",
    "coverage": "서로 다른 충족 키워드 수 / 전체 키워드 수 (반복 등장은 1회)",
    "fallback": "키워드 0개면 C2·C3 모두 B4 BM25 점수 사용(기록), 모든 문서 Coverage 0이면 C2 = B4 순서",
}


def norm_text(t: str) -> str:
    return re.sub(r"\s+", "", unicodedata.normalize("NFKC", t).lower())


def keywords(stem: str) -> list[str]:
    t = unicodedata.normalize("NFKC", stem).lower().replace("’", "'").replace("‘", "'")
    out = [re.sub(r"\s+", "", m) for m in ARTICLE_RE.findall(t)]
    t2 = ARTICLE_RE.sub(" ", t)
    for w in WORD_RE.findall(t2):
        w = re.sub(r"'s$", "", w).strip("'.-")
        if not w:
            continue
        if HANGUL_RUN.search(w):
            if re.search(r"[a-z]", w):          # 'a회'·'b년' 같은 문항 변수 표기는 키워드에서 제외
                continue
            core = re.sub(r"[0-9]+", "", w)
            for j in JOSA:
                if core.endswith(j) and len(core) - len(j) >= 2:
                    core = core[: -len(j)]
                    break
            if len(core) >= 2 and core not in KO_STOP:
                out.append(core)
            out.extend(n for n in re.findall(r"[0-9]+", w) if len(n) >= 2)
            continue
        if w in STOP or (len(w) == 1 and w.isalpha()):
            continue
        if w.isdigit():
            out.append(w)
            continue
        out.append(s_stem(w))
    seen, kw = set(), []
    for k in out:
        if k not in seen:
            seen.add(k); kw.append(k)
    return kw


class BM25X(BM25):
    def __init__(self, docs):
        super().__init__(docs)
        self.ndocs = [norm_text(d) for d in docs]

    def score_vec(self, toks: list[str], dedup: bool) -> np.ndarray:
        s = np.zeros(self.n)
        c = Counter(toks)
        for w, k in c.items():
            i = self.vocab.get(w)
            if i is not None:
                a, b = self.off[i], self.off[i + 1]
                s[self.d[a:b]] += (1 if dedup else k) * self.w[a:b]
        return s

    def coverage_vec(self, kws: list[str]) -> np.ndarray:
        cov = np.zeros(self.n)
        for k in kws:
            if HANGUL_RUN.search(k) or ARTICLE_RE.fullmatch(k):
                cov[[j for j, d in enumerate(self.ndocs) if k in d]] += 1
            else:
                i = self.vocab.get(k)
                if i is not None:
                    cov[self.d[self.off[i]:self.off[i + 1]]] += 1
        return cov / max(len(kws), 1)


def topk(scores: np.ndarray, k=K_CAND, positive=True):
    idx = np.argsort(-scores, kind="stable")[:k]
    return [(int(i), float(scores[i])) for i in idx if (scores[i] > 0 or not positive)]


def cmd_embed(a) -> int:
    from rag.corpus_manager import metered_embedder
    qs = load_questions(ROOT / "data/dev/dev_all.csv")
    RUNS.mkdir(parents=True, exist_ok=True)
    e = metered_embedder()
    vecs = e._embed([q.stem for q in qs], config.EMBED_QUERY_MODEL)
    np.savez(Q2VEC, qids=np.array([q.qid for q in qs]), vecs=vecs.astype(np.float32))
    rep = {"n": len(qs), "requests": e.requests, "tokens": e.tokens, "usd": round(e.tokens / 1e6 * 0.02, 6), "model": config.EMBED_QUERY_MODEL,
           "text": "Question.stem (선택지 제외 질문 본문)"}
    (RUNS / "embed_q2.json").write_text(json.dumps(rep, ensure_ascii=False, indent=1), encoding="utf-8")
    print(rep)
    return 0


METHODS = ["dense_q1", "dense_q2", "bm25_b1", "bm25_b2", "bm25_b3", "bm25_b4", "cov_c2", "cov_c3",
           "hyb_q1", "hyb_q2", "hyb_c2", "hyb_c3", "hyb_q1c3", "hyb_q1b3"]
METHOD_DOC = {
    "dense_q1": "Dense, 질의 Q1(질문+전체 선택지) — 기존", "dense_q2": "Dense, 질의 Q2(질문 본문)",
    "bm25_b1": "BM25 Q1 질의 토큰 반복 반영 — 기존(2-B-3)", "bm25_b2": "BM25 Q2 반복 반영", "bm25_b3": "BM25 Q1 질의 토큰 중복 제거",
    "bm25_b4": "BM25 Q2 중복 제거 (C1 대조군)", "cov_c2": "Coverage-first: Coverage 내림차순 → B4 BM25", "cov_c3": "0.5·Coverage + 0.5·MinMax(B4 BM25), 전체 청크",
    "hyb_q1": "RRF(dense_q1, bm25_b1) — 기존 Hybrid(2-B-3)", "hyb_q2": "RRF(dense_q2, bm25_b2)", "hyb_c2": "RRF(dense_q2, cov_c2)",
    "hyb_c3": "RRF(dense_q2, cov_c3)", "hyb_q1c3": "RRF(dense_q1, cov_c3)",
    "hyb_q1b3": "RRF(dense_q1, bm25_b3) — 실험 B에서 개선된 B3를 Dense와 결합(실험 D 취지로 추가)"}


def cmd_run(a) -> int:
    qs = load_questions(ROOT / "data/dev/dev_all.csv")
    z1, z2 = np.load(Q1VEC, allow_pickle=True), np.load(Q2VEC, allow_pickle=True)
    v1 = {str(k): v for k, v in zip(z1["qids"], z1["vecs"])}
    v2 = {str(k): v for k, v in zip(z2["qids"], z2["vecs"])}
    ix = {"ewha": ExactChromaIndex(config.EWHA_COLLECTION, ROOT / "chroma_db")}
    for c, (p, _) in CORPORA.items():
        ix[c] = ExactChromaIndex(config.EXT_COLLECTION, ROOT / p)
    bm = {k: BM25X(x.docs) for k, x in ix.items()}
    if DST.exists():
        shutil.rmtree(DST)
    (DST / "query_embeddings").mkdir(parents=True)
    shutil.copy2(Q1VEC, DST / "query_embeddings" / "q1_question_options.npz")
    shutil.copy2(Q2VEC, DST / "query_embeddings" / "q2_stem.npz")
    shutil.copy2(RUNS / "embed_q2.json", DST / "query_embeddings" / "q2_embed_usage.json")
    timing = Counter()
    kwrows, rows, metas = [], [], {}
    for n, q in enumerate(qs, 1):
        q1, q2 = q.render(), q.stem
        t1, t2 = tokenize(q1), tokenize(q2)
        kws = keywords(q2)
        opt_only = sorted(set(t1) - set(t2))
        ewha_hits = [Hit(Chunk(**json.loads(ix["ewha"].metas[i]["chunk_json"])), s, r)
                     for r, (i, s) in enumerate(ix["ewha"].top_k(v1[q.qid], K_FINAL), 1)]
        route, why = BaselineV0.route(q1, ewha_hits)
        kr = {"question_id": q.qid, "route": route, "q1_text": q1, "q2_text": q2, "q1_tokens": t1, "q2_tokens": t2,
              "q1_tokens_dedup": sorted(set(t1)), "q2_tokens_dedup": sorted(set(t2)), "option_only_tokens": opt_only,
              "keywords": kws, "n_keywords": len(kws), "keyword_df": {}, "coverage_all_zero": {}, "fallback": {}}
        res = {}
        dbs = ["ewha"] if route == "ewha" else list(CORPORA)
        for db in dbs:
            x, b = ix[db], bm[db]
            R = {}
            s0 = time.perf_counter()
            R["dense_q1"] = x.top_k(v1[q.qid], K_CAND); s1 = time.perf_counter()
            R["dense_q2"] = x.top_k(v2[q.qid], K_CAND); s2 = time.perf_counter()
            sc = {"bm25_b1": b.score_vec(t1, False), "bm25_b2": b.score_vec(t2, False), "bm25_b3": b.score_vec(t1, True), "bm25_b4": b.score_vec(t2, True)}
            for m, v in sc.items():
                R[m] = topk(v)
            s3 = time.perf_counter()
            cov = b.coverage_vec(kws) if kws else np.zeros(b.n)
            b4 = sc["bm25_b4"]
            kr["keyword_df"][db] = {k: int(round(float(c))) for k, c in zip(kws, [b.coverage_vec([k]).sum() for k in kws])}
            kr["coverage_all_zero"][db] = bool(cov.max() == 0)
            kr["fallback"][db] = "no_keywords→B4" if not kws else ("coverage_all_zero→B4" if cov.max() == 0 else "")
            if not kws or cov.max() == 0:
                c2 = topk(b4)
                c3 = topk(b4)
                c3s = b4
            else:
                order = np.lexsort((np.arange(b.n), -b4, -cov))[:K_CAND]
                c2 = [(int(i), float(cov[i])) for i in order]
                rng = b4.max() - b4.min()
                c3s = 0.5 * cov + 0.5 * ((b4 - b4.min()) / rng if rng > 0 else np.zeros(b.n))
                c3 = topk(c3s)
            R["cov_c2"], R["cov_c3"] = c2, c3
            s4 = time.perf_counter()
            R["hyb_q1"] = [(i, s) for i, s, _, _ in rrf(R["dense_q1"], R["bm25_b1"], K_CAND)]
            R["hyb_q2"] = [(i, s) for i, s, _, _ in rrf(R["dense_q2"], R["bm25_b2"], K_CAND)]
            R["hyb_c2"] = [(i, s) for i, s, _, _ in rrf(R["dense_q2"], R["cov_c2"], K_CAND)]
            R["hyb_c3"] = [(i, s) for i, s, _, _ in rrf(R["dense_q2"], R["cov_c3"], K_CAND)]
            R["hyb_q1c3"] = [(i, s) for i, s, _, _ in rrf(R["dense_q1"], R["cov_c3"], K_CAND)]
            R["hyb_q1b3"] = [(i, s) for i, s, _, _ in rrf(R["dense_q1"], R["bm25_b3"], K_CAND)]
            s5 = time.perf_counter()
            timing[f"{db}_dense_each"] += (s2 - s0) / 2; timing[f"{db}_bm25_each"] += (s3 - s2) / 4
            timing[f"{db}_coverage_c2c3"] += s4 - s3; timing[f"{db}_rrf_5"] += s5 - s4
            out = {}
            for m in METHODS:
                lst = []
                for r, (i, s) in enumerate(R[m], 1):
                    cid = x.ids[i]
                    metas[(db, cid)] = i
                    e = [cid, round(s, 6)]
                    if m in ("cov_c2", "cov_c3", "bm25_b4"):
                        e += [round(float(cov[i]), 4), round(float(b4[i]), 4)]
                    lst.append(e)
                out[m] = lst
            res[db] = out
        kwrows.append(kr)
        rows.append({"question_id": q.qid, "route": route, "route_reason": why, "results": res})
        if n % 27 == 0:
            print(f"[{n}/{len(qs)}]", flush=True)
    with open(DST / "retrieval_results.jsonl", "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    with open(DST / "query_keywords.jsonl", "w", encoding="utf-8") as f:
        for r in kwrows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    with open(DST / "chunk_texts.jsonl", "w", encoding="utf-8") as f:
        for (db, cid), i in sorted(metas.items()):
            m = ix[db].metas[i] or {}
            title = (f"이화여자대학교 학칙 p.{json.loads(m['chunk_json'])['page_start']}-{json.loads(m['chunk_json'])['page_end']}" if db == "ewha"
                     else m.get("title", ""))
            f.write(json.dumps({"db": db, "id": cid, "source_id": "ewha.pdf" if db == "ewha" else m.get("source_id"), "title": title,
                                "domain": "ewha" if db == "ewha" else m.get("domain"), "text": ix[db].docs[i]}, ensure_ascii=False) + "\n")
    nq = Counter(r["route"] for r in rows)
    cfg = {"experiment": "2-B-3-B Query Ablation & Keyword Coverage-Aware Retrieval", "date": "2026-11-27",
           "corpora": {c: {"db": p, "version": v, "chunks": ix[c].count()} for c, (p, v) in CORPORA.items()},
           "ewha": {"db": "chroma_db", "collection": config.EWHA_COLLECTION, "chunks": ix["ewha"].count()},
           "routing": "Baseline 규칙(Q1 기준). 학칙 경로 문항은 학칙 DB만, 외부 경로 문항은 코퍼스 3개만 검색",
           "routes": dict(nq), "queries": {"Q1": "Question.render() (질문 + 전체 선택지)", "Q2": "Question.stem (선택지만 제외, 제시문·사례·숫자 유지)"},
           "query_vectors": {"Q1": "runs/corpus_compare_20261127/qvecs_dev_v1.npz (2-B-3과 같음)", "Q2": "새 임베딩 (query_embeddings/q2_embed_usage.json)"},
           "bm25": {"k1": 1.2, "b": 0.75, "tokenizer": TOKENIZER_DOC, "dedup": "질의 토큰 중복 제거 = 서로 다른 토큰마다 1회 합산(문서 tf·idf 그대로)"},
           "keywords": KEYWORD_DOC, "ko_stop": sorted(KO_STOP), "josa": JOSA, "methods": METHOD_DOC,
           "rrf": {"k": 60, "candidates": K_CAND, "weights": "동일"}, "final_top_k": K_FINAL,
           "timing_total_s": {k: round(v, 3) for k, v in timing.items()},
           "timing_note": "합계(초). 외부는 88문항 × 코퍼스별, 학칙은 47문항. Coverage는 C2·C3 합산(한글 키워드 부분 문자열 검사 포함)",
           "candidate_storage": "retrieval_results.jsonl: [chunk_id, 점수(, coverage, B4 BM25)] 상위 50, 본문·출처·제목·분야는 chunk_texts.jsonl"}
    (DST / "config.json").write_text(json.dumps(cfg, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(cfg["timing_total_s"]))
    return 0


# ───────────────────── 분석 ─────────────────────
def load():
    rows = {json.loads(l)["question_id"]: json.loads(l) for l in (DST / "retrieval_results.jsonl").read_text(encoding="utf-8").splitlines()}
    kw = {json.loads(l)["question_id"]: json.loads(l) for l in (DST / "query_keywords.jsonl").read_text(encoding="utf-8").splitlines()}
    ct = {(json.loads(l)["db"], json.loads(l)["id"]): json.loads(l) for l in (DST / "chunk_texts.jsonl").read_text(encoding="utf-8").splitlines()}
    return rows, kw, ct


def subjects(qs):
    base = {json.loads(l)["question_id"]: json.loads(l) for l in
            (ROOT / "runs/20261126-135621_baseline_v0_dev_v1/results.jsonl").read_text(encoding="utf-8").splitlines()}
    return {q.qid: ("ewha" if base[q.qid]["domain"] == "ewha" else q.meta.get("subject")) for q in qs}


CAP_SKIP = set("Which What Who Whom Whose When Where Why How The A An In On Of For To If As At By This That These Those It Its He She They "
               "His Her Their There Under According Consider Suppose Assume Is Are Was Were Do Does Did Can Could Would Should Will May "
               "Might Must I II III IV V Mr Mrs Ms Dr Yes No Not And Or But After Before During Although Because Since While Given "
               "Question Questions Statement Statements Option Options".split())


def qtype(q, route, kws):
    """정답·근거 미참조 규칙 분류 (우선순위 순). 가설 검증용 기록일 뿐 라우팅에 쓰지 않음."""
    stem = q.stem
    if route == "ewha":
        return "T1_학칙"
    if len(kws) <= 6:
        return "T5_선택지의존(짧은 질문)"
    if len(kws) >= 25:
        return "T4_사례·제시문(다조건)"
    caps = [w for w in re.findall(r"(?<![.?!]\s)(?<!^)\b[A-Z][a-zA-Z'\-]+", stem) if w not in CAP_SKIP]
    if caps:
        return "T2_고유명사·용어"
    return "T3_개념·의미"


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


def cmd_report(a) -> int:
    qs = load_questions(ROOT / "data/dev/dev_all.csv")
    Q = {q.qid: q for q in qs}
    subj = subjects(qs)
    rows, kw, ct = load()
    reg = json.loads(REG.read_text(encoding="utf-8"))
    add = REC / "evidence_additions.json"
    if add.exists():
        for k, v in json.loads(add.read_text(encoding="utf-8")).items():
            if k.startswith("_"):
                continue
            r = reg.setdefault(k, {"full_groups": [], "partial": []})
            if v.get("full_groups"):
                r["full_groups"] = v["full_groups"]; r["full_groups_corpora"] = v.get("full_groups_corpora", list(CORPORA))
            r["partial"] = sorted(set(r.get("partial", [])) | set(v.get("partial", [])))
            r.setdefault("added_2b3b", []).extend(v.get("partial", []) + [x for g in v.get("full_groups", []) for x in g])
            r["not_evidence"] = sorted(set(r.get("not_evidence", [])) | set(v.get("not_evidence", [])))
    prior_t = json.loads((PRIOR / "stats.json").read_text(encoding="utf-8"))["targets"]
    v1src = {ct[k]["source_id"] for k in ct if k[0] == "v1"} | {(m or {}).get("source_id") for m in ExactChromaIndex(config.EXT_COLLECTION, ROOT / "chroma_db").metas}
    v1ids = set(ExactChromaIndex(config.EXT_COLLECTION, ROOT / "chroma_db").ids)

    def tops(k, c, m, n=K_FINAL):
        r = rows[k]
        db = "ewha" if r["route"] == "ewha" else c
        return [e[0] for e in r["results"][db][m][:n]], db

    combos = [(c, m) for c in CORPORA for m in METHODS]
    # ── 근거 ──
    ev = []
    for k in sorted(reg):
        e = reg[k]
        if not e.get("full_groups") and not e.get("partial"):
            continue
        for c, m in combos:
            ids5, db = tops(k, c, m)
            ids50, _ = tops(k, c, m, K_CAND)
            groups = e.get("full_groups", []) if c in e.get("full_groups_corpora", list(CORPORA)) else []
            partial = set(e.get("partial", []))
            allev = {x for g in groups for x in g}
            common_groups = [g for g in groups if all(x in v1ids or db == "ewha" for x in g)]
            first = next((i + 1 for i, x in enumerate(ids50) if x in allev), None)
            gcov = [any(x in ids5 for x in g) for g in groups]
            base5, _ = tops(k, "v1", "dense_q1")
            ev.append({"question_id": k, "subject": subj[k], "type": qtype(Q[k], rows[k]["route"], kw[k]["keywords"]), "corpus": c, "method": m,
                       "level": "FULL" if groups else "PARTIAL_ONLY", "common_evidence": bool(common_groups) if groups else None,
                       "hit5": any(gcov) if groups else None, "recall5": round(sum(gcov) / len(groups), 3) if groups else None,
                       "all_required5": all(gcov) if groups else None, "mrr50": (round(1 / first, 4) if first else 0.0) if groups else None,
                       "first_evidence_rank": first,
                       "partial_hit5": bool(partial & set(ids5)) if partial else None,
                       "partial_hit5_common": bool({x for x in partial if x in v1ids or db == "ewha"} & set(ids5)) if {x for x in partial if x in v1ids or db == "ewha"} else None,
                       "evidence_ranks": {x: (ids50.index(x) + 1 if x in ids50 else None) for x in sorted(allev | partial)},
                       "baseline_evidence_lost": [x for x in (allev | partial) if x in base5 and x not in ids5],
                       "baseline_evidence_recovered": [x for x in (allev | partial) if x not in base5 and x in ids5],
                       "new_evidence_2b3b": [x for x in e.get("added_2b3b", []) if x in ids5], "top5": ids5})
    wcsv(DST / "evidence_coverage.csv", ev)

    def agg(sel, common=False):
        out = {}
        for c, m in combos:
            rs = [x for x in ev if x["corpus"] == c and x["method"] == m and sel(x)]
            f = [x for x in rs if x["level"] == "FULL" and (x["common_evidence"] or not common)]
            pk = "partial_hit5_common" if common else "partial_hit5"
            pa = [x for x in rs if x[pk] is not None]
            out[f"{c}:{m}"] = {"n_full": len(f), "hit5": sum(x["hit5"] for x in f), "recall5": round(float(np.mean([x["recall5"] for x in f])), 3) if f else None,
                               "all_req": sum(x["all_required5"] for x in f), "mrr50": round(float(np.mean([x["mrr50"] for x in f])), 3) if f else None,
                               "n_partial": len(pa), "partial_hit5": sum(x[pk] for x in pa),
                               "baseline_lost": sum(len(x["baseline_evidence_lost"]) for x in rs), "recovered": sum(len(x["baseline_evidence_recovered"]) for x in rs)}
        return out

    # ── 문서 집중·분야·선택지 어휘 유입 ──
    bmx = {}
    conc = []
    for k, r in rows.items():
        for c, m in combos:
            ids5, db = tops(k, c, m)
            if db == "ewha" and c != "v1":
                continue
            src = Counter(ct[(db, i)]["source_id"] for i in ids5)
            nums = {(ct[(db, i)]["source_id"], cnum(i)) for i in ids5}
            adj = sum(1 for i in ids5 if (ct[(db, i)]["source_id"], (cnum(i) or -9) - 1) in nums or (ct[(db, i)]["source_id"], (cnum(i) or -9) + 1) in nums)
            dm = DOM.get(subj[k])
            # 선택지 어휘 주도 청크: Q1 BM25 점수 중 선택지에만 있는 토큰의 기여가 절반을 넘는 청크(문서 토큰 집합으로 계산)
            oo = set(kw[k]["option_only_tokens"])
            q1t = Counter(kw[k]["q1_tokens"])
            opt_led = 0
            for i in ids5:
                dt = set(tokenize(ct[(db, i)]["text"]))
                tot = sum(q1t[t] for t in dt & set(q1t))
                oc = sum(q1t[t] for t in dt & oo)
                opt_led += bool(tot and oc / tot > 0.5)
            conc.append({"question_id": k, "subject": subj[k], "route": r["route"], "type": qtype(Q[k], r["route"], kw[k]["keywords"]),
                         "corpus": "ewha" if db == "ewha" else c, "method": m, "distinct_sources": len(src), "max_same_source": max(src.values(), default=0),
                         "top_source": src.most_common(1)[0][0] if src else "", "monopoly_ge4": max(src.values(), default=0) >= 4, "n_results": len(ids5), "adjacent_chunks": adj,
                         "conan_nara": sum(ct[(db, i)]["source_id"] in V2B_ONLY for i in ids5),
                         "new_source": sum(ct[(db, i)]["source_id"] not in v1src and db != "ewha" for i in ids5),
                         "domain_match": sum(ct[(db, i)]["domain"] == dm for i in ids5) if dm else None,
                         "option_led_chunks": opt_led,
                         "mean_keyword_coverage": round(float(np.mean([len({x for x in kw[k]["keywords"] if (x in set(tokenize(ct[(db, i)]['text'])) or x in norm_text(ct[(db, i)]['text']))}) / max(len(kw[k]['keywords']), 1) for i in ids5])), 3) if ids5 else 0.0,
                         "top5": ids5})
    wcsv(DST / "document_concentration.csv", conc)

    def aggc(sel):
        out = {}
        for c in ["ewha", *CORPORA]:
            for m in METHODS:
                rs = [x for x in conc if x["corpus"] == c and x["method"] == m and sel(x)]
                if not rs:
                    continue
                dmr = [x["domain_match"] for x in rs if x["domain_match"] is not None]
                out[f"{c}:{m}"] = {"n": len(rs), "distinct_sources": round(float(np.mean([x["distinct_sources"] for x in rs])), 2),
                                   "monopoly_ge4": sum(x["monopoly_ge4"] for x in rs), "adjacent_ratio": round(sum(x["adjacent_chunks"] for x in rs) / (5 * len(rs)), 3),
                                   "domain_match": round(sum(dmr) / (5 * len(dmr)), 3) if dmr else None,
                                   "option_led_ratio": round(sum(x["option_led_chunks"] for x in rs) / (5 * len(rs)), 3),
                                   "keyword_coverage": round(float(np.mean([x["mean_keyword_coverage"] for x in rs])), 3),
                                   "conan_q": sum(x["conan_nara"] > 0 for x in rs), "conan_slots": sum(x["conan_nara"] for x in rs),
                                   "new_source_slots": sum(x["new_source"] for x in rs)}
        return out

    ext = lambda x: x["route"] == "external"
    stats = {"evidence_all": agg(lambda x: True), "evidence_common": agg(lambda x: True, common=True),
             "evidence_by_type": {t: agg(lambda x, t=t: x["type"] == t) for t in sorted({x["type"] for x in ev})},
             "concentration_external": aggc(ext), "concentration_law": aggc(lambda x: ext(x) and x["subject"] == "law"),
             "concentration_nonlaw": aggc(lambda x: ext(x) and x["subject"] != "law"), "concentration_ewha": aggc(lambda x: x["route"] == "ewha"),
             "concentration_by_type": {t: aggc(lambda x, t=t: x["type"] == t and x["corpus"] in ("ewha", "v1")) for t in sorted({x["type"] for x in conc})}}
    # ── 질의 구성 비교 / 키워드 ──
    qa = []
    for q in qs:
        k = q.qid
        r = {"question_id": k, "subject": subj[k], "route": rows[k]["route"], "type": qtype(q, rows[k]["route"], kw[k]["keywords"]),
             "q1_tokens": len(kw[k]["q1_tokens"]), "q2_tokens": len(kw[k]["q2_tokens"]), "option_only_tokens": len(kw[k]["option_only_tokens"]),
             "q1_dup_tokens": len(kw[k]["q1_tokens"]) - len(kw[k]["q1_tokens_dedup"]), "q2_dup_tokens": len(kw[k]["q2_tokens"]) - len(kw[k]["q2_tokens_dedup"]),
             "n_keywords": kw[k]["n_keywords"], "keywords": kw[k]["keywords"]}
        for c in CORPORA:
            for a_, b_ in [("dense_q1", "dense_q2"), ("bm25_b1", "bm25_b2"), ("hyb_q1", "hyb_q2"), ("bm25_b1", "bm25_b3"), ("bm25_b2", "bm25_b4"),
                           ("bm25_b4", "cov_c2"), ("bm25_b4", "cov_c3"), ("hyb_q2", "hyb_c3"), ("hyb_q1", "hyb_q1c3"), ("hyb_q1", "hyb_q1b3")]:
                A, B_ = set(tops(k, c, a_)[0]), set(tops(k, c, b_)[0])
                r[f"{c}:{a_}~{b_}_overlap"] = len(A & B_)
            if rows[k]["route"] == "ewha":
                break
        qa.append(r)
    wcsv(DST / "query_ablation.csv", qa)
    kc = []
    for k in rows:
        for c in (["v1"] if rows[k]["route"] == "ewha" else CORPORA):
            db = "ewha" if rows[k]["route"] == "ewha" else c
            for m in ["bm25_b4", "cov_c2", "cov_c3", "hyb_c3"]:
                ids5, _ = tops(k, c, m)
                covs = [len({x for x in kw[k]["keywords"] if (x in set(tokenize(ct[(db, i)]['text'])) or x in norm_text(ct[(db, i)]['text']))}) / max(len(kw[k]['keywords']), 1) for i in ids5]
                kc.append({"question_id": k, "corpus": db, "method": m, "n_keywords": kw[k]["n_keywords"], "top5_coverage": [round(x, 3) for x in covs],
                           "fallback": kw[k]["fallback"].get(db, ""), "top5": ids5})
    wcsv(DST / "keyword_coverage_comparison.csv", kc)
    # ── 유형 분석 ──
    tq = []
    for q in qs:
        k = q.qid
        row = {"question_id": k, "subject": subj[k], "type": qtype(q, rows[k]["route"], kw[k]["keywords"]), "n_keywords": kw[k]["n_keywords"],
               "has_evidence": k in reg and bool(reg[k].get("full_groups") or reg[k].get("partial"))}
        for m in METHODS:
            x = [e for e in ev if e["question_id"] == k and e["corpus"] == "v1" and e["method"] == m]
            if x:
                row[f"v1:{m}_evidence"] = (f"R{x[0]['recall5']}|r{x[0]['first_evidence_rank']}" if x[0]["level"] == "FULL"
                                           else f"P{int(bool(x[0]['partial_hit5']))}")
        tq.append(row)
    wcsv(DST / "question_type_analysis.csv", tq)
    stats["type_counts"] = dict(Counter(r["type"] for r in tq))
    stats["type_evidence_questions"] = dict(Counter(r["type"] for r in tq if r["has_evidence"]))
    # ── 법률 유입 / 코퍼스 비교 ──
    wcsv(DST / "legal_document_intrusion.csv", [{"question_id": x["question_id"], "subject": x["subject"], "law": x["subject"] == "law", "method": x["method"],
                                                 "conan_nara_in_top5": x["conan_nara"], "top5": x["top5"]} for x in conc if x["corpus"] == "v2b" and x["route"] == "external"])
    cc = []
    for c, m in combos:
        e1, e2 = stats["evidence_common"][f"{c}:{m}"], stats["evidence_all"][f"{c}:{m}"]
        co = stats["concentration_external"].get(f"{c}:{m}", {})
        cc.append({"corpus": c, "method": m, **{f"common_{k}": v for k, v in e1.items()}, **{f"all_{k}": v for k, v in e2.items()}, **{f"ext_{k}": v for k, v in co.items()}})
    wcsv(DST / "corpus_comparison.csv", cc)
    stats["keyword_stats"] = {"mean_keywords": round(float(np.mean([kw[k]["n_keywords"] for k in kw])), 2),
                              "zero_keywords": [k for k in kw if kw[k]["n_keywords"] == 0],
                              "coverage_all_zero": {db: [k for k in kw if kw[k]["coverage_all_zero"].get(db)] for db in DBS},
                              "mean_option_only_tokens": round(float(np.mean([len(kw[k]["option_only_tokens"]) for k in kw])), 1),
                              "mean_q1_dup": round(float(np.mean([len(kw[k]["q1_tokens"]) - len(kw[k]["q1_tokens_dedup"]) for k in kw])), 1),
                              "mean_q2_dup": round(float(np.mean([len(kw[k]["q2_tokens"]) - len(kw[k]["q2_tokens_dedup"]) for k in kw])), 1)}
    stats["targets_prior"] = prior_t
    (DST / "stats.json").write_text(json.dumps(stats, ensure_ascii=False, indent=1), encoding="utf-8")
    for key in ["evidence_all", "evidence_common"]:
        print(key)
        for c, m in combos:
            x = stats[key][f"{c}:{m}"]
            print(f"  {c}:{m:9s} full {x['hit5']}/{x['n_full']} R{x['recall5']} all{x['all_req']} mrr{x['mrr50']} | P {x['partial_hit5']}/{x['n_partial']} | lost {x['baseline_lost']} rec {x['recovered']}")
    return 0


# ───────────────────── 학칙 LLM (B-low) ─────────────────────
def cmd_ewha_llm(a) -> int:
    from nr_recovery import FORCE
    from rag.answer import extract_letter
    from rag.llm import QuestionSession, audit_scope, http_audit, make_backend
    from rag.safe_log import scrub
    qs = load_questions(ROOT / "data/dev/dev_all.csv")
    rows, kw, ct = load()
    ew = [q for q in qs if rows[q.qid]["route"] == "ewha"]
    ix = ExactChromaIndex(config.EWHA_COLLECTION, ROOT / "chroma_db")
    meta = dict(zip(ix.ids, ix.metas))

    def msgs(q, m):
        hits = [Hit(Chunk(**json.loads(meta[e[0]]["chunk_json"])), e[1], r) for r, e in enumerate(rows[q.qid]["results"]["ewha"][m][:K_FINAL], 1)]
        return [{"role": "system", "content": prompts.SYSTEM_RAG}, {"role": "user", "content": prompts.user_rag(q, hits)}]

    # 기존 응답 풀: Baseline 입력(= v1 B-low 1회차), v2a·v2b B-low 1회차 (학칙 경로는 같은 입력)
    pool = {}
    srcs = [("v1_B-low", ROOT / "runs/20261126-235150_ef_expB_low_lenonly"), ("v2a_B-low", ROOT / "runs/corpus_compare_20261127/20261127-033708_v2a"),
            ("v2b_B-low", ROOT / "runs/corpus_compare_20261127/20261127-035108_v2b")]
    prev = {}
    for name, d in srcs:
        res = {json.loads(l)["question_id"]: json.loads(l) for l in (d / "results.jsonl").read_text(encoding="utf-8").splitlines()}
        calls = {}
        for l in (d / "calls.jsonl").read_text(encoding="utf-8").splitlines():
            x = json.loads(l)
            calls.setdefault(x["question_id"], []).append(x)
        for q in ew:
            key = json.dumps(calls[q.qid][0]["messages"], ensure_ascii=False)
            pool.setdefault((q.qid, key), (name, res[q.qid], calls[q.qid]))
            prev.setdefault(q.qid, {})[name] = res[q.qid]
    backend = make_backend(False)
    base = dict(config.DEFAULT_GEN_PARAMS)

    def solve(q, m):
        ms = msgs(q, m)
        key = json.dumps(ms, ensure_ascii=False)
        if (q.qid, key) in pool:
            name, r, cs = pool[(q.qid, key)]
            return {"question_id": q.qid, "method": m, "reused_from": name, "pred": r["pred"], "correct": r["correct"],
                    "answered_round": r["answered_round"], "n_calls_new": 0, "errors": []}, []
        sess = QuestionSession(backend, q.qid, defaults={**base, "reasoning_effort": "low"})
        out = {"question_id": q.qid, "method": m, "reused_from": "", "pred": None, "correct": False, "answered_round": None, "errors": [], "fail_reason": ""}
        calls = []
        with audit_scope(f"{q.qid}#ew{m}"):
            try:
                o1 = sess.chat(ms, tag="r1_low")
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
                m2 = [ms[0], {"role": "user", "content": ms[1]["content"] + FORCE.format(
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
        au = http_audit(f"{q.qid}#ew{m}")
        out.update(correct=out["pred"] == q.gold, n_calls_new=sess.calls_used, http_ok=au["ok"], http_failed=au["failed"],
                   r1_finish=calls[0].get("finish_reason"))
        return out, calls

    m = "hyb_q1"
    rd = RUNS / f"{time.strftime('%Y%m%d-%H%M%S')}_ewha_{m}"
    rd.mkdir(parents=True)
    R, C, retried = {}, {}, []
    todo = ew
    t0 = time.time()
    for p in range(4):
        if p:
            print(f"API 오류 {len(todo)}문항 재실행 {p}회차 (60초 대기)", flush=True)
            time.sleep(60)
        with cf.ThreadPoolExecutor(max_workers=a.workers) as ex:
            for out, calls in ex.map(lambda q: solve(q, m), todo):
                if out["question_id"] in R:
                    retried.append({"pass": p, "previous": R[out["question_id"]], "previous_calls": C[out["question_id"]]})
                R[out["question_id"]], C[out["question_id"]] = out, calls
        todo = [q for q in ew if R[q.qid]["errors"] and R[q.qid]["pred"] is None]
        if not todo:
            break
    wall = round(time.time() - t0, 1)
    for name, data in [("results.jsonl", [R[q.qid] for q in ew]), ("calls.jsonl", [c for q in ew for c in C[q.qid]]), ("api_error_attempts.jsonl", retried)]:
        with open(rd / name, "w", encoding="utf-8") as f:
            for x in data:
                f.write(json.dumps(x, ensure_ascii=False, default=str) + "\n")
    (rd / "config.json").write_text(json.dumps({"method": m, "questions": len(ew), "params_r1": {**base, "reasoning_effort": "low"},
                                                 "params_r2": {**base, "reasoning_effort": "none"}, "wall_s": wall, "workers": a.workers,
                                                 "reuse_pool": [s[0] for s in srcs]}, ensure_ascii=False, indent=1), encoding="utf-8")
    # 결과 표 (results 디렉터리)
    (DST / "texts").mkdir(exist_ok=True)
    shutil.copy2(rd / "calls.jsonl", DST / "texts" / "ewha_hyb_q1_calls.jsonl")
    er = []
    for q in ew:
        x = R[q.qid]
        pv = prev[q.qid]
        er.append({"question_id": q.qid, "gold": q.gold, "hybrid_pred": x["pred"], "hybrid_correct": x["correct"], "hybrid_answered_round": x["answered_round"],
                   "hybrid_reused_from": x["reused_from"], "hybrid_new_calls": x["n_calls_new"], "hybrid_r1_finish": x.get("r1_finish", ""),
                   "hybrid_fail_reason": x.get("fail_reason", ""),
                   **{f"dense_{n}_pred": pv[n]["pred"] for n in pv}, **{f"dense_{n}_correct": pv[n]["correct"] for n in pv},
                   "dense_correct_count_of3": sum(pv[n]["correct"] for n in pv),
                   "dense_top5": [e[0] for e in rows[q.qid]["results"]["ewha"]["dense_q1"][:5]],
                   "hybrid_top5": [e[0] for e in rows[q.qid]["results"]["ewha"][m][:5]]})
    wcsv(DST / "ewha_evaluation.csv", er)
    print(f"RUN_DIR {rd.relative_to(ROOT)}  hybrid 정답 {sum(x['correct'] for x in R.values())}/{len(ew)}  새 호출 {sum(x['n_calls_new'] for x in R.values())}  "
          f"재사용 {sum(bool(x['reused_from']) for x in R.values())}  wall {wall}s")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    for c in ("embed", "run", "report"):
        sp.add_parser(c)
    e = sp.add_parser("ewha-llm"); e.add_argument("--workers", type=int, default=3)
    a = ap.parse_args()
    return {"embed": cmd_embed, "run": cmd_run, "report": cmd_report, "ewha-llm": cmd_ewha_llm}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
