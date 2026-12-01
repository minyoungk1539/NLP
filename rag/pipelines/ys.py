"""윤서(oesnooy) Dev v1 114/135 파이프라인 재현 + 추가 개선 변형.

원본: origin/oesnooy experiments/dev-v1-114 (pipeline.md, reference_code/).
- 학칙: Q1(문제+전체 선택지) Dense + BM25 RRF(k=60) Top5 → 풀이(low) → 잘렸을 때만 강제 답변(none)
- 외부(MMLU): 검색 분석(none) → 생성 질의 1개 → 외부 Corpus v1(27,930청크) Dense Top5
             → 풀이(low) → 잘렸을 때만 강제 답변(none)
프롬프트 문구는 원본 그대로 옮겼다.

설정 키 (추가 개선 실험)
  solve_effort   외부 풀이 reasoning_effort ('low' 원본 | 'medium')
  votes          외부 풀이 표 수 (1 원본). 2표째부터 temperature 0.7. 잘린 표는 강제 답변으로 복구해 표에 넣는다
  multi_query    True면 생성 질의 + Q1 두 질의의 Dense 순위를 RRF로 합친다 (LLM 호출 추가 없음)
  top_k          외부 컨텍스트 청크 수 (5 원본)
  ctx_perm       True면 2표째부터 컨텍스트 순서를 바꾼다 (표 다양화)
  adaptive       True면 1표가 잘리지 않고 답하면 그대로 끝(2호출). 잘린 문항(어려운 문항)에만 남은 3호출을 쓴다:
                 강제 답변(none) + 같은 컨텍스트로 reasoning none 풀이 2회(t=0, t=0.7) → 다수결(동률이면 강제 답변)
"""
from __future__ import annotations

import json
import re
import random
from collections import Counter

import numpy as np

from .. import config
from ..answer import extract_letter
from ..bm25 import BM25, rrf
from ..embeddings import make_embedder
from ..index import load_or_build
from ..parser import Question
from .base import Pipeline, Prediction

EXT_DIR = config.ROOT / "index" / "ext_v1"

OUTPUT_RULE = (
    "Finish your reply with exactly one final line of the form [ANSWER]: (X), "
    "where X is one of the valid option letters. Do not write the [ANSWER] tag anywhere else."
)
SYSTEM_RAG = (
    "You are a careful expert who answers multiple-choice questions. "
    "Questions may be written in Korean or English. "
    "You are given passages retrieved from the Ewha Womans University regulations (이화여자대학교 학칙). "
    "Use them when they are relevant to the question; if they are not relevant, rely on your own knowledge. "
    "Reason briefly, then give your final choice.\n" + OUTPUT_RULE
)
SYSTEM_RAG_EXT = (
    "You are a careful expert who answers multiple-choice questions. "
    "Questions may be written in Korean or English. "
    "You are given passages retrieved from reference texts (Wikipedia articles and open university textbooks). "
    "Use them when they are relevant to the question; if they are not relevant, rely on your own knowledge. "
    "Reason briefly, then give your final choice.\n" + OUTPUT_RULE
)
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
FORCE = (
    "\n\n---\n"
    "PREVIOUS ATTEMPTS (unverified intermediate result)\n"
    "Previous attempts at this question stopped before giving a valid final answer. The latest reasoning is below. "
    "Treat it as an unverified draft that may contain errors.\n"
    "<previous_reasoning>\n{prev}\n</previous_reasoning>\n"
    "{prev_resp}"
    "\nInstructions: This is the final attempt. Based on the previous reasoning, you MUST now choose exactly one of the valid "
    "options. Do not restart the derivation. State your choice in one or two sentences and end with the required "
    "[ANSWER]: (X) line, where X is one of the valid letters.\n\n{letters}"
)
FIELD_RE = {"info": r"information needed", "query": r"search query", "field": r"relevant academic field",
            "method": r"recommended retrieval method"}
_EWHA_HINT_RE = re.compile(r"[가-힣]|\bEwha\b", re.IGNORECASE)
GEN = {"temperature": 0.0, "max_tokens": 4096}


def parse_analysis(text: str | None) -> dict:
    out = {k: None for k in FIELD_RE}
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
    if out["query"]:
        out["query"] = out["query"].splitlines()[0].strip().strip('"').strip("`").strip()
    return out


def letters_line(q: Question) -> str:
    return "Valid letters: " + ", ".join(q.letters)


def ewha_context(hits) -> str:
    parts = []
    for r, (c, _) in enumerate(hits, start=1):
        pages = f"p.{c.page_start}" if c.page_start == c.page_end else f"p.{c.page_start}-{c.page_end}"
        parts.append(f"[{r}] (학칙 {pages})\n{c.text}")
    return "\n\n".join(parts)


def ext_context(passages: list[dict]) -> str:
    return "\n\n".join(f"[{i + 1}] {p['title']}\n{p['text']}" for i, p in enumerate(passages))


class YSRag(Pipeline):
    name = "ys"
    CFG: dict = dict(solve_effort="low", ewha_effort="low", votes=1, multi_query=False, top_k=5, ctx_perm=False,
                     adaptive=False)

    def setup(self) -> None:
        self.cfg = dict(YSRag.CFG, **type(self).CFG)
        import openai.resources.chat  # noqa: F401  (스레드에서 처음 import하면 Python 3.14에서 _DeadlockError)
        import openai.resources.embeddings  # noqa: F401
        self.embedder = make_embedder(getattr(self.args, "mock", False))
        self.ewha = load_or_build("ewha_fixed800", self.embedder)
        self.ewha_bm25 = BM25([c.text for c in self.ewha.chunks])
        V = np.load(EXT_DIR / "vectors.npy")
        self.ext_vecs = V / np.linalg.norm(V, axis=1, keepdims=True).clip(1e-12)
        with open(EXT_DIR / "chunks.jsonl", encoding="utf-8") as f:
            self.ext_chunks = [json.loads(l) for l in f]

    def describe(self) -> dict:
        return {"cfg": self.cfg, "ext_corpus": "oesnooy chroma v1 external_corpus (ext-d61ec9ca52, 27,930 chunks)"}

    # ── 검색 ──
    def _ewha_hits(self, q: Question):
        q1 = q.render()
        qv = self.embedder.embed_queries([q1])[0]
        ev = self.ewha.vectors
        sims = (ev @ qv) / (np.linalg.norm(ev, axis=1) * np.linalg.norm(qv)).clip(1e-12)
        dense = list(np.argsort(-sims, kind="stable")[:50])
        s = np.array(self.ewha_bm25.scores(q1))
        bm = [i for i in np.argsort(-s, kind="stable")[:50] if s[i] > 0]
        fused = rrf([dense, bm])[:5]
        return [(self.ewha.chunks[i], sc) for i, sc in fused]

    def _ext_passages(self, queries: list[str]) -> list[dict]:
        qv = self.embedder.embed_queries(queries)
        qv = qv / np.linalg.norm(qv, axis=1, keepdims=True).clip(1e-12)
        sims = self.ext_vecs @ qv.T
        rankings = [list(np.argsort(-sims[:, j], kind="stable")[:50]) for j in range(sims.shape[1])]
        fused = [(i, float(sims[i, 0])) for i in rankings[0]] if len(rankings) == 1 else rrf(rankings)
        return [{**self.ext_chunks[i], "score": round(sc, 4)} for i, sc in fused[: self.cfg["top_k"]]]

    # ── 풀이 + 강제 답변 ──
    def _solve(self, llm, q, system, user, effort, temperature, tag):
        msgs = [{"role": "system", "content": system}, {"role": "user", "content": user}]
        out = llm.chat(msgs, tag=tag, reasoning_effort=effort, **dict(GEN, temperature=temperature))
        rec = llm.last
        letter, method = extract_letter(out, q.letters)
        if letter in q.letters:
            return letter, out, method, False
        if rec is None or rec.finish_reason != "length" or llm.remaining <= 0:
            return None, out, "none", False
        pr = f"<previous_visible_response>\n{out}\n</previous_visible_response>\n" if (out or "").strip() else ""
        m2 = [msgs[0], {"role": "user", "content": user + FORCE.format(
            prev=rec.reasoning or "(none — the previous call returned no reasoning)", prev_resp=pr, letters=letters_line(q))}]
        o2 = llm.chat(m2, tag=tag + "_force", reasoning_effort="none", **GEN)
        l2, m2_ = extract_letter(o2, q.letters)
        return (l2 if l2 in q.letters else None), (out or "") + "\n--- force ---\n" + (o2 or ""), "force_" + m2_, True

    def predict(self, q, llm) -> Prediction:
        if _EWHA_HINT_RE.search(q.render()):
            hits = self._ewha_hits(q)
            user = f"Context:\n{ewha_context(hits)}\n\nQuestion:\n{q.render()}\n\n{letters_line(q)}"
            letter, out, method, forced = self._solve(llm, q, SYSTEM_RAG, user, self.cfg["ewha_effort"], 0.0, "answer")
            return Prediction(letter, out, method, {"route": "ewha", "forced": forced,
                                                    "retrieved": [{"chunk_id": c.chunk_id, "pages": [c.page_start, c.page_end], "score": round(float(sc), 4)} for c, sc in hits]})

        # 외부: 검색 분석 → 질의 → Dense Top-k
        a_out = llm.chat([{"role": "user", "content": RAW_PROMPT.format(question_with_choices=q.render()) + FORMAT_NOTE}],
                         tag="analysis", reasoning_effort="none", **GEN)
        parsed = parse_analysis(a_out)
        query = parsed["query"] if (parsed["query"] and llm.last and llm.last.finish_reason != "length") else None
        queries = [query] if query else [q.render()]
        if query and self.cfg["multi_query"]:
            queries.append(q.render())
        passages = self._ext_passages(queries)

        if self.cfg["adaptive"]:
            return self._adaptive(llm, q, passages, query, parsed)

        votes, outs, forced_n = [], [], 0
        n = self.cfg["votes"]
        for i in range(n):
            # 남은 표 수만큼 호출을 남겨 둔다 (강제 답변은 남는 호출이 있을 때만)
            if llm.remaining <= 0:
                break
            ps = passages
            if i > 0 and self.cfg["ctx_perm"]:
                ps = passages[:]
                random.Random(f"{q.qid}-{i}").shuffle(ps)
            user = f"Context:\n{ext_context(ps)}\n\nQuestion:\n{q.render()}\n\n{letters_line(q)}"
            reserve = n - i - 1
            if llm.remaining - reserve <= 1:      # 이 표가 강제 답변까지 쓰면 뒤 표가 사라질 때: 강제 답변 없이
                out = llm.chat([{"role": "system", "content": SYSTEM_RAG_EXT}, {"role": "user", "content": user}],
                               tag=f"answer{i}", reasoning_effort=self.cfg["solve_effort"],
                               **dict(GEN, temperature=0.0 if i == 0 else 0.7))
                l, m = extract_letter(out, q.letters)
                l = l if l in q.letters else None
                f = False
            else:
                l, out, m, f = self._solve(llm, q, SYSTEM_RAG_EXT, user, self.cfg["solve_effort"],
                                           0.0 if i == 0 else 0.7, f"answer{i}")
            forced_n += f
            outs.append((out, m))
            if l:
                votes.append(l)
        if votes:
            c = Counter(votes)
            letter = max(c.items(), key=lambda kv: (kv[1], -votes.index(kv[0])))[0]
        else:
            letter = None
        info = {"route": "external", "query": query, "field": parsed["field"], "votes": votes, "forced": forced_n,
                "ext_retrieved": [p["id"] for p in passages]}
        return Prediction(letter, outs[0][0] if outs else "", outs[0][1] if outs else "none", info)


    def _adaptive(self, llm, q, passages, query, parsed) -> Prediction:
        user = f"Context:\n{ext_context(passages)}\n\nQuestion:\n{q.render()}\n\n{letters_line(q)}"
        base = [{"role": "system", "content": SYSTEM_RAG_EXT}, {"role": "user", "content": user}]
        info = {"route": "external", "query": query, "field": parsed["field"], "ext_retrieved": [p["id"] for p in passages]}
        letter, out, method, forced = self._solve(llm, q, SYSTEM_RAG_EXT, user, self.cfg["solve_effort"], 0.0, "answer0")
        info["forced"] = int(forced)
        if not forced:
            return Prediction(letter, out, method, info)
        votes = [letter] if letter else []
        extra = []
        for i, t in enumerate((0.0, 0.7)):
            if llm.remaining <= 0:
                break
            o = llm.chat(base, tag=f"none{i}", reasoning_effort="none", **dict(GEN, temperature=t))
            l, _ = extract_letter(o, q.letters)
            l = l if l in q.letters else None
            extra.append(l)
            if l:
                votes.append(l)
        info["votes"] = votes
        info["adaptive_votes"] = {"force": letter, "none": extra}
        if not votes:
            return Prediction(None, out, "none", info)
        c = Counter(votes)
        best = max(c.items(), key=lambda kv: (kv[1], -votes.index(kv[0])))[0]
        return Prediction(best, out, method if best == letter else "adaptive_vote", info)


def _variant(name: str, **cfg):
    return type(f"YS_{name}", (YSRag,), {"name": name, "CFG": cfg})


YS_VARIANTS = [
    _variant("ys_repro"),                                                      # 윤서 114/135 재현
    _variant("ys_mq", multi_query=True),                                       # + 생성 질의·Q1 RRF
    _variant("ys_med", solve_effort="medium"),                                 # + 풀이 medium
    _variant("ys_vote3", votes=3),                                             # + 풀이 3표 다수결 (≤5호출)
    _variant("ys_vote3_perm", votes=3, ctx_perm=True),                         # + 3표, 표마다 컨텍스트 순서 바꿈
    _variant("ys_mq_vote3", multi_query=True, votes=3),
    _variant("ys_adapt", adaptive=True),                                       # 잘린 문항에만 추가 호출 (강제+none 2표)
]
