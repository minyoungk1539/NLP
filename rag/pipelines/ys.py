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
SYSTEM_NOCTX = (
    "You are a careful expert who answers multiple-choice questions. "
    "Questions may be written in Korean or English. "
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
        # 외부 Corpus(133MB)는 MMLU 검색을 쓰는 변형에서만 읽는다. 최종안(ys_noctx_sc_fx)은 필요 없다.
        needs_ext = (not self.cfg.get("noctx")) or self.cfg.get("third") in ("rag", "optrag", "judge_ev")
        self.ext_vecs, self.ext_chunks = None, []
        if needs_ext:
            V = np.load(EXT_DIR / "vectors.npy")
            self.ext_vecs = V / np.linalg.norm(V, axis=1, keepdims=True).clip(1e-12)
            with open(EXT_DIR / "chunks.jsonl", encoding="utf-8") as f:
                self.ext_chunks = [json.loads(l) for l in f]

    # ── 12/02 few-shot CoT (MMLU-Pro 공식 평가 방식: validation 70문항의 CoT 예시) ──
    def _fs_load(self):
        if getattr(self, "_fs", None) is not None:
            return
        import pandas as pd
        d = pd.read_parquet(config.DEV_DIR / "_cache" / "mmlu_pro_val.parquet")
        ex = []
        for _, r in d.iterrows():
            opts = "\n".join(f"({l}) {o}" for l, o in zip("ABCDEFGHIJ", list(r["options"])))
            cot = re.sub(r"^A:\s*", "", str(r["cot_content"]).strip())
            cot = re.sub(r"The answer is \(([A-J])\)\.?\s*$", r"[ANSWER]: (\1)", cot)
            ex.append({"q": f"{r['question'].strip()}\n{opts}", "a": cot, "cat": r["category"]})
        cache = config.ROOT / "index" / "fewshot_val_q.npy"
        if cache.exists():
            E = np.load(cache)
        else:
            E = self.embedder.embed_queries([e["q"] for e in ex])
            np.save(cache, E)
        self._fs = (ex, E / np.linalg.norm(E, axis=1, keepdims=True).clip(1e-12))

    def _fs_prefix(self, q) -> str:
        k = self.cfg.get("fewshot")
        if not k:
            return ""
        self._fs_load()
        ex, E = self._fs
        v = self.embedder.embed_queries([q.render()])[0]
        idx = list(np.argsort(-(E @ (v / max(np.linalg.norm(v), 1e-12))))[:k])
        parts = [f"Example {j + 1}:\nQuestion:\n{ex[i]['q']}\nAnswer: {ex[i]['a']}" for j, i in enumerate(idx)]
        return ("Solved example questions (for answer style only; they are not the question you must answer):\n\n"
                + "\n\n".join(parts) + "\n\n---\n\n")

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

    def _combo_passages(self, query: str, q: Question) -> list[dict]:
        """생성 질의·Q1 RRF 상위 6개 + 선택지마다 (질의+선택지) 1위 중 새 청크, 최대 cfg['top_k']개 (LLM 호출 없음)."""
        texts = [query, q.render()] + [f"{query} {v}" for v in q.options.values()]
        E = self.embedder.embed_queries(texts)
        E = E / np.linalg.norm(E, axis=1, keepdims=True).clip(1e-12)
        S = self.ext_vecs @ E.T
        rk = lambda j, k: list(np.argsort(-S[:, j], kind="stable")[:k])
        ids = [i for i, _ in rrf([rk(0, 50), rk(1, 50)])[:6]]
        for j in range(2, len(texts)):
            for i in rk(j, 3):
                if i not in ids:
                    ids.append(i)
                    break
        ids = ids[: self.cfg["top_k"]]
        return [{**self.ext_chunks[i], "score": 0.0} for i in ids]

    # ── 풀이 + 강제 답변 ──
    def _solve(self, llm, q, system, user, effort, temperature, tag):
        msgs = [{"role": "system", "content": system}, {"role": "user", "content": user}]
        out = llm.chat(msgs, tag=tag, reasoning_effort=effort, **dict(GEN, temperature=temperature))
        rec = llm.last
        letter, method = extract_letter(out, q.letters)
        if letter in q.letters:
            return letter, out, method, False
        if rec is None or llm.remaining <= 0:
            return None, out, "none", False
        # 12/02: 추론만 하고 빈 본문으로 끝나는 경우(finish_reason=stop)도 강제 답변으로 복구 (force_stop)
        if rec.finish_reason != "length" and not self.cfg.get("force_stop"):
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

        if self.cfg.get("noctx"):                  # 12/02 비교군: 검색 없이 같은 풀이(low) + 강제 답변
            body = q.render() + (f"\n\nRead the question again:\n{q.render()}" if self.cfg.get("re2") else "")
            user = self._fs_prefix(q) + f"Question:\n{body}\n\n{letters_line(q)}"
            if self.cfg.get("sb"):                 # Step-Back prompting (Zheng et al., 2023): 원리 먼저, 그다음 적용
                user += ("\n\nFirst step back: name the general principle, rule, doctrine or concept this question tests and "
                         "state it precisely. Then apply it to the specific facts and options, and choose.")
            if self.cfg.get("sc"):                # 적응형 self-consistency: t=0 두 번, 다르면 세 번째 (강제 답변 포함)
                vs, fs, outs = [], 0, []
                third = self.cfg.get("third", "solve")
                info = {"route": "external", "noctx": True}
                for i in range(self.cfg.get("maxv", 3)):
                    if i == 2 and (len(vs) == 2 and vs[0] == vs[1]):
                        break
                    if i >= 3:                     # maxv>3: 세 표가 모두 다를 때만 계속
                        cc = Counter(v for v in vs if v).most_common(2)
                        if cc and cc[0][1] >= 2 and (len(cc) == 1 or cc[0][1] > cc[1][1]):
                            break
                    if llm.remaining <= 0:
                        break
                    cands = list(dict.fromkeys(v for v in vs if v))
                    if i == 2 and third != "solve":
                        l, o, m, f, tinfo = self._third(llm, q, user, cands, third)
                        info["third"] = tinfo
                    elif self.cfg.get("perm") and i > 0 and (pm := _perm_map(q, i)):
                        pu, back = pm
                        l, o, m, f = self._solve(llm, q, SYSTEM_NOCTX, self._fs_prefix(q) + f"Question:\n{pu}\n\n{letters_line(q)}",
                                                 self.cfg["solve_effort"], 0.0, f"answer{i}")
                        info.setdefault("perm_raw", []).append(l)
                        l = back.get(l) if l else None
                    else:
                        l, o, m, f = self._solve(llm, q, SYSTEM_NOCTX, user, self.cfg["solve_effort"], 0.0, f"answer{i}")
                    fs += f
                    vs.append(l)
                    outs.append((o, m))
                ps = [v for v in vs if v]
                letter = None
                if ps:
                    c = Counter(ps)
                    letter = max(c.items(), key=lambda kv: (kv[1], -ps.index(kv[0])))[0]
                if third.startswith("judge") and len(vs) == 3 and vs[2]:
                    letter = vs[2]                 # 비교 판정 호출의 선택이 최종 답
                info.update(forced=fs, votes=vs)
                return Prediction(letter, outs[0][0] if outs else "", outs[0][1] if outs else "none", info)
            votes, forced_n, outs = [], 0, []
            n = self.cfg["votes"]
            for i in range(n):
                if llm.remaining <= 0:
                    break
                if llm.remaining - (n - i - 1) <= 1:   # 뒤 표를 위해 강제 답변 생략
                    o = llm.chat([{"role": "system", "content": SYSTEM_NOCTX}, {"role": "user", "content": user}], tag=f"answer{i}",
                                 reasoning_effort=self.cfg["solve_effort"], **dict(GEN, temperature=0.0 if i == 0 else 0.7))
                    l, m = extract_letter(o, q.letters)
                    l, f = (l if l in q.letters else None), False
                else:
                    l, o, m, f = self._solve(llm, q, SYSTEM_NOCTX, user, self.cfg["solve_effort"], 0.0 if i == 0 else 0.7, f"answer{i}")
                forced_n += f
                outs.append((o, m))
                if l:
                    votes.append(l)
            letter = None
            if votes:
                c = Counter(votes)
                letter = max(c.items(), key=lambda kv: (kv[1], -votes.index(kv[0])))[0]
            info = {"route": "external", "forced": forced_n, "noctx": True, "votes": votes}
            if self.cfg.get("pot") and q.options and llm.remaining > 0:
                from ..pot import is_numeric_question
                if is_numeric_question(q.options):
                    pl, pinfo = self._pot(llm, q, [])
                    info["pot"] = dict(pinfo, solve_letter=letter)
                    if pl:
                        letter = pl
            return Prediction(letter, outs[0][0] if outs else "", outs[0][1] if outs else "none", info)

        # 외부: 검색 분석 → 질의 → Dense Top-k
        a_out = llm.chat([{"role": "user", "content": RAW_PROMPT.format(question_with_choices=q.render()) + FORMAT_NOTE}],
                         tag="analysis", reasoning_effort="none", **GEN)
        parsed = parse_analysis(a_out)
        query = parsed["query"] if (parsed["query"] and llm.last and llm.last.finish_reason != "length") else None
        queries = [query] if query else [q.render()]
        if query and self.cfg["multi_query"]:
            queries.append(q.render())
        if self.cfg.get("retr") == "combo" and q.options:
            passages = self._combo_passages(query or q.render(), q)
        else:
            passages = self._ext_passages(queries)

        if self.cfg.get("wiki"):
            from ..wiki import wiki_passages
            try:                                   # 위키 오류로 문항을 잃지 않도록 코퍼스만으로 진행
                passages = passages + wiki_passages(query or q.stem[:200], self.embedder, top_k=self.cfg["wiki"])
            except Exception:
                pass

        if self.cfg.get("filter"):                 # 12/02: 관련 청크만 남기기 (none 1호출). 남는 게 없으면 검색 없이 풀이
            listing = "\n\n".join(f"[{i + 1}] {p['title']}\n{p['text']}" for i, p in enumerate(passages))
            fo = llm.chat([{"role": "user", "content": FILTER_TASK.format(ctx=listing, q=q.render())}], tag="filter",
                          reasoning_effort="none", **dict(GEN, max_tokens=400))
            m = re.findall(r"KEEP\s*[:：]\s*([^\n]*)", fo or "", re.I)
            keep = sorted({int(x) for x in re.findall(r"\d+", m[-1])} if m else set())
            kept = [passages[i - 1] for i in keep if 1 <= i <= len(passages)]
            finfo = {"route": "external", "query": query, "ext_retrieved": [p["id"] for p in passages], "kept": keep}
            if kept:
                user = f"Context:\n{ext_context(kept)}\n\nQuestion:\n{q.render()}\n\n{letters_line(q)}"
                l, o, mth, f = self._solve(llm, q, SYSTEM_RAG_EXT, user, self.cfg["solve_effort"], 0.0, "answer0")
            else:
                user = f"Question:\n{q.render()}\n\n{letters_line(q)}"
                l, o, mth, f = self._solve(llm, q, SYSTEM_NOCTX, user, self.cfg["solve_effort"], 0.0, "answer0")
            finfo["forced"] = int(f)
            return Prediction(l, o, mth, finfo)

        if self.cfg["adaptive"]:
            return self._adaptive(llm, q, passages, query, parsed)
        if self.cfg.get("mode"):
            return self._mode(llm, q, passages, query, parsed)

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
            user = self._fs_prefix(q) + f"Context:\n{ext_context(ps)}\n\nQuestion:\n{q.render()}\n\n{letters_line(q)}"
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
        if self.cfg.get("pot") and q.options and llm.remaining > 0:
            from ..pot import is_numeric_question
            if is_numeric_question(q.options):
                pl, pinfo = self._pot(llm, q, passages)
                info["pot"] = dict(pinfo, solve_letter=letter)
                if pl:
                    letter = pl
        return Prediction(letter, outs[0][0] if outs else "", outs[0][1] if outs else "none", info)


    # ── 12/02 오후: 두 표가 갈린 문항의 세 번째 호출 ──
    def _ext_top(self, query: str, k: int) -> list[dict]:
        v = self.embedder.embed_queries([query])[0]
        s = self.ext_vecs @ (v / max(np.linalg.norm(v), 1e-12))
        return [{**self.ext_chunks[i], "score": round(float(s[i]), 4)} for i in np.argsort(-s, kind="stable")[:k]]

    def _cand_evidence(self, q, cands) -> list[dict]:
        """후보 선택지마다 (문제 + 선택지 문장)으로 검색해 상위 2개씩 (중복 제거)."""
        out, seen = [], set()
        for c in cands:
            for p in self._ext_top(f"{q.stem[-1500:]}\n{q.options.get(c, '')}", 2):
                if p["id"] not in seen:
                    seen.add(p["id"]); out.append(p)
        return out

    def _third(self, llm, q, user, cands, kind):
        info = {"kind": kind, "cands": cands}
        eff = self.cfg["solve_effort"]
        if kind == "med":
            return (*self._solve(llm, q, SYSTEM_NOCTX, user, "medium", 0.0, "answer2"), info)
        if kind in ("rag", "optrag"):
            ps = self._ext_passages([q.render()]) if kind == "rag" else self._cand_evidence(q, cands)
            info["ext_retrieved"] = [p["id"] for p in ps]
            u = f"Context:\n{ext_context(ps)}\n\nQuestion:\n{q.render()}\n\n{letters_line(q)}"
            return (*self._solve(llm, q, SYSTEM_RAG_EXT, u, eff, 0.0, "answer2"), info)
        # judge / judge_ev: 두 풀이를 비교해 고른다 (Universal Self-Consistency / Comparing candidate answers)
        if len(cands) < 2:
            return (*self._solve(llm, q, SYSTEM_NOCTX, user, eff, 0.0, "answer2"), info)
        sols = []
        recs = {r.tag: r for r in llm.records}
        for j, tag in enumerate(("answer0", "answer1")):
            r = recs.get(tag)
            fr = recs.get(tag + "_force")
            rs = ((r.reasoning or "") if r else "")[-1500:]
            vis = ((fr.output if fr else None) or (r.output if r else "") or "")[-1200:]
            sols.append(f"Solution {j + 1}:\n<reasoning_excerpt>\n{rs}\n</reasoning_excerpt>\n<reply>\n{vis}\n</reply>")
        ctx = ""
        if kind == "judge_ev":
            ps = self._cand_evidence(q, cands)
            info["ext_retrieved"] = [p["id"] for p in ps]
            ctx = f"Reference passages (may or may not be relevant):\n{ext_context(ps)}\n\n"
        u = (f"{ctx}Question:\n{q.render()}\n\nTwo independent attempts reached different answers "
             f"({' vs '.join('(' + c + ')' for c in cands)}).\n\n" + "\n\n".join(sols) + "\n\n" + JUDGE_TASK + f"\n\n{letters_line(q)}")
        return (*self._solve(llm, q, JUDGE_SYSTEM, u, eff, 0.0, "answer2"), info)

    def _pot(self, llm, q, passages):
        """계산형 문항: LLM이 파이썬 코드를 쓰고 로컬에서 실행해 출력값을 선택지에 맞춘다 (1호출)."""
        from ..pot import extract_code, match_option, run_code
        user = (f"Context:\n{ext_context(passages)}\n\nQuestion:\n{q.render()}\n\n" + POT_TASK) if passages else \
               (f"Question:\n{q.render()}\n\n" + POT_TASK)
        o = llm.chat([{"role": "system", "content": POT_SYSTEM}, {"role": "user", "content": user}], tag="pot",
                     reasoning_effort=self.cfg.get("pot_effort", "low"), **GEN)
        code = extract_code(o)
        info = {"code": bool(code), "fin": llm.last.finish_reason if llm.last else None}
        if not code:
            return None, info
        out = run_code(code)
        info["stdout"] = (out or "")[-200:]
        if out is None:
            return None, info
        letter, err = match_option(out, q.options)
        info.update(letter=letter, err=err)
        return letter, info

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


    # ── 12/01 잘림 대응 실험 (mode) ──────────────────────────────────
    def _system(self) -> str:
        extra = EXTRA_RULES.get(self.cfg.get("rules") or "", "")
        return SYSTEM_RAG_EXT.replace("\n" + OUTPUT_RULE, ("\n" + extra if extra else "") + "\n" + OUTPUT_RULE)

    def _solve_chain(self, llm, q, system, user, letters, effort, n_cont, tag="answer0"):
        """풀이 → (잘리면) 이어서 생각하기 n_cont회 → (그래도 잘리면) 강제 답변. 반환: letter, out, method, trace"""
        trace = {"trunc": [], "cont_used": 0, "forced": 0}
        msgs = [{"role": "system", "content": system}, {"role": "user", "content": user}]
        out = llm.chat(msgs, tag=tag, reasoning_effort=effort, **GEN)
        rec = llm.last
        trace["trunc"].append(rec.finish_reason == "length")
        letter, method = extract_letter(out, letters)
        if letter in letters:
            return letter, out, method, trace
        if rec.finish_reason != "length":
            return None, out, "none", trace
        prev, prev_out = rec.reasoning, out
        for k in range(n_cont):
            if llm.remaining <= 1:                      # 강제 답변 1회는 남긴다
                break
            pr = f"<previous_visible_response>\n{prev_out}\n</previous_visible_response>\n" if (prev_out or "").strip() else ""
            m = [msgs[0], {"role": "user", "content": user + CONTINUE.format(
                prev=prev or "(none)", prev_resp=pr, letters="Valid letters: " + ", ".join(letters))}]
            out = llm.chat(m, tag=f"{tag}_cont{k}", reasoning_effort=effort, **GEN)
            rec = llm.last
            trace["cont_used"] += 1
            trace["trunc"].append(rec.finish_reason == "length")
            letter, method = extract_letter(out, letters)
            if letter in letters:
                return letter, out, "cont_" + method, trace
            if rec.finish_reason != "length":
                return None, out, "none", trace
            prev, prev_out = rec.reasoning, out
        if llm.remaining <= 0:
            return None, out, "none", trace
        pr = f"<previous_visible_response>\n{prev_out}\n</previous_visible_response>\n" if (prev_out or "").strip() else ""
        m2 = [msgs[0], {"role": "user", "content": user + FORCE.format(
            prev=prev or "(none — the previous call returned no reasoning)", prev_resp=pr, letters="Valid letters: " + ", ".join(letters))}]
        o2 = llm.chat(m2, tag=tag + "_force", reasoning_effort="none", **GEN)
        trace["forced"] = 1
        l2, m2_ = extract_letter(o2, letters)
        return (l2 if l2 in letters else None), (out or "") + "\n--- force ---\n" + (o2 or ""), "force_" + m2_, trace

    def _mode(self, llm, q, passages, query, parsed) -> Prediction:
        mode = self.cfg["mode"]
        system = self._system()
        ctx = ext_context(passages)
        info = {"route": "external", "query": query, "field": parsed["field"], "ext_retrieved": [p["id"] for p in passages], "mode": mode}
        user = f"Context:\n{ctx}\n\nQuestion:\n{q.render()}\n\n{letters_line(q)}"

        if mode == "nothink":
            votes, outs = [], []
            sysn = system.replace("Reason briefly, then give your final choice.", NOTHINK_NOTE)
            for i in range(self.cfg.get("n", 4)):
                if llm.remaining <= 0:
                    break
                o = llm.chat([{"role": "system", "content": sysn}, {"role": "user", "content": user}], tag=f"nothink{i}",
                             reasoning_effort="none", **dict(GEN, temperature=0.0 if i == 0 else 0.7))
                l, m = extract_letter(o, q.letters)
                outs.append((o, m, llm.last.finish_reason))
                if l in q.letters:
                    votes.append(l)
            info.update(votes=votes, forced=0, trunc=[f == "length" for _, _, f in outs])
            if not votes:
                return Prediction(None, outs[0][0] if outs else "", "none", info)
            c = Counter(votes)
            best = max(c.items(), key=lambda kv: (kv[1], -votes.index(kv[0])))[0]
            return Prediction(best, outs[0][0], outs[0][1], info)

        letters, user_solve = q.letters, user
        if mode == "plan":
            o = llm.chat([{"role": "system", "content": POE_SYSTEM}, {"role": "user", "content": user + "\n\n" + PLAN_TASK}],
                         tag="plan", reasoning_effort="none", **dict(GEN, max_tokens=1500))
            info["plan_len"] = len(o or "")
            user_solve = user + "\n\nAnalysis notes written before solving (check them, do not redo them from scratch):\n" + (o or "")
        if mode == "poe":
            o = llm.chat([{"role": "system", "content": POE_SYSTEM}, {"role": "user", "content": user + "\n\n" + POE_TASK}],
                         tag="eliminate", reasoning_effort="none", **dict(GEN, max_tokens=1024))
            m = re.findall(r"KEEP\s*[:：]\s*([^\n]*)", o or "", re.I)
            keep = [l for l in dict.fromkeys(re.findall(r"\b([A-J])\b", m[-1] if m else "")) if l in q.letters]
            info["keep"] = keep
            if 2 <= len(keep) <= 4 and q.options:
                letters = keep
                shown = "\n".join(f"({k}) {q.options[k]}" for k in keep)
                user_solve = (f"Context:\n{ctx}\n\nQuestion:\n{q.stem}\n{shown}\n\n"
                              f"Valid letters: {', '.join(keep)}")
        letter, out, method, trace = self._solve_chain(llm, q, system, user_solve, letters, self.cfg["solve_effort"],
                                                       self.cfg.get("cont", 0))
        info.update(trace, forced=trace["forced"])
        return Prediction(letter, out, method, info)


CONTINUE = (
    "\n\n---\n"
    "PREVIOUS ATTEMPT (unverified intermediate result)\n"
    "A previous attempt at this question stopped before giving a valid final answer. Its reasoning is below. "
    "Treat it as an unverified draft that may contain errors.\n"
    "<previous_reasoning>\n{prev}\n</previous_reasoning>\n"
    "{prev_resp}"
    "\nInstructions: Do NOT restart and repeat the same derivation from the beginning. Briefly check the key steps of the "
    "previous reasoning, continue from where it stopped, and finish efficiently. Then give your final choice in the required "
    "format.\n\n{letters}"
)  # 윤서 nr_recovery.py의 CONTINUE 그대로 (s1 budget forcing의 '이어서 생각하기'에 해당)

EXTRA_RULES = {
    # TALE(토큰 예산 명시) + 팀원·오류 분석이 짚은 잘림 원인 4가지를 직접 금지
    "budget": (
        "Thinking budget: keep your private reasoning short, about 1,000 words at most. Long reasoning is cut off and the answer is lost.\n"
        "- Do not try to recall exact case names, citations, authors, dates or which source a fact comes from; reason from the rule or concept itself.\n"
        "- Take the question exactly as written. Do not speculate about typos, missing facts, other jurisdictions, or whether several options could be right; pick the single best option.\n"
        "- When the passages address the question, rely on them before your memory.\n"
        "- Narrow to the two strongest options, name the one fact or rule that separates them, choose, and stop.\n"
        "- Once you have chosen, do not re-check or reconsider."
    ),
    # Chain of Draft (Xu et al., 2025) 지시문
    "cod": "Think step by step, but only keep a minimum draft for each thinking step, with 5 words at most.",
}
NOTHINK_NOTE = ("Write your reasoning in the reply, briefly (about 100-250 words): say what is being tested, use the passages if relevant, "
                "eliminate wrong options, then give your final choice.")
POE_SYSTEM = ("You are a careful expert screening multiple-choice options. Questions may be written in Korean or English. "
              "Passages retrieved from reference texts are provided; use them when relevant.")
POE_TASK = ("Task: Do not solve the question fully. Eliminate every option that is clearly wrong. Keep the 2 to 4 options that could "
            "still be correct, always including the one you currently think is most likely. Give at most one short phrase per "
            "eliminated option, then end with exactly one line: KEEP: <letters separated by commas>")


FILTER_TASK = ("Below are passages retrieved for a multiple-choice question.\n\nPassages:\n{ctx}\n\nQuestion:\n{q}\n\n"
               "Task: Do not answer the question. For each passage, decide whether it explicitly states a specific fact, rule, "
               "definition, doctrine or figure that directly helps decide which option is correct. Passages that are only on the "
               "same general topic do NOT count. End with exactly one line: KEEP: <passage numbers separated by commas, or NONE>")
POT_SYSTEM = ("You are an expert in business, finance, accounting and economics calculations. "
              "You solve quantitative questions by writing a short, correct Python program.")
POT_TASK = ("Task: Write one self-contained Python 3 program (standard library only) that computes the quantity the question asks "
            "for. Define each given value as a named variable, write each formula on its own line with a short comment, and use "
            "the standard textbook convention for the topic (e.g. 360-day banker's year for ordinary interest, end-of-period "
            "cash flows unless stated otherwise). The program must print only the final numeric answer on the last line, "
            "with no units or text; if the question asks for several numbers, print them on one line separated by spaces "
            "in the order the options list them. Put the program in a single ```python code block. Do not state an option letter.")
PLAN_TASK = ("Task: Do not give a final answer yet. Write compact analysis notes in this exact structure:\n"
             "Issue: <what the question tests, one sentence>\n"
             "Governing rule/fact: <the decisive rule, definition or fact, citing a passage number if one states it>\n"
             "Options: one line per option, '<letter>: plausible/wrong - <reason in at most 12 words>'\n"
             "Leading options: <the one or two letters still standing>")


JUDGE_SYSTEM = ("You are a careful expert who adjudicates between candidate answers to a multiple-choice question. "
                "Reason briefly, then give your final choice.\n" + OUTPUT_RULE)
JUDGE_TASK = ("Task: Identify the exact point where the two attempts diverge. Check that point against the question's wording "
              "and the established rule, definition or fact (and the reference passages, if any are given and relevant). "
              "Decide which answer is correct. Choose a third option only if both attempts are clearly wrong.")
_CROSS_REF_RE = re.compile(r"\b(?:above|below|both|neither|all of the|none of the)\b|\(?\b[A-J]\)?\s*(?:and|or|&)\s*\(?[A-J]\b", re.I)


def _perm_map(q, i: int):
    """i=1: 선택지 순서 뒤집기, i=2: 절반만큼 회전. 다른 선택지를 가리키는 선택지가 있으면 None (원래 순서 유지)."""
    L = q.letters
    if not q.options or len(L) < 3 or any(_CROSS_REF_RE.search(t) for t in q.options.values()):
        return None
    n = len(L)
    idx = list(range(n))[::-1] if i == 1 else [(j + n // 2) % n for j in range(n)]
    shown = "\n".join(f"({L[j]}) {q.options[L[idx[j]]]}" for j in range(n))
    return f"{q.stem}\n{shown}", {L[j]: L[idx[j]] for j in range(n)}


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
    # 12/01 잘림 대응 (mode)
    _variant("ys_base2", mode="solve"),                                        # mode 경로로 원본과 같은 동작 (구현 확인용)
    _variant("ys_budget", mode="solve", rules="budget"),                       # TALE 예산 + 원인별 금지 규칙
    _variant("ys_cod", mode="solve", rules="cod"),                             # Chain of Draft
    _variant("ys_cont", mode="solve", cont=2),                                 # 잘리면 이어서 생각하기 최대 2회 → 강제 (≤5호출)
    _variant("ys_nothink4", mode="nothink", n=4),                              # reasoning none 4표 (NoThinking + 병렬)
    _variant("ys_poe", mode="poe"),                                            # 소거로 2~4개 남긴 뒤 풀이 (≤4호출)
    _variant("ys_budget_cont", mode="solve", rules="budget", cont=2),
    _variant("ys_poe_budget", mode="poe", rules="budget"),
    _variant("ys_poe_cont", mode="poe", cont=1),
    _variant("ys_top10", top_k=10),
    _variant("ys_high", mode="solve", solve_effort="high"),
    _variant("ys_wiki", wiki=3),                                               # 코퍼스 Top5 + 위키백과(api.php) Top3
    _variant("ys_plan", mode="plan"),                                          # none로 구조화 분석 메모 → low 풀이
    _variant("ys_combo", retr="combo", top_k=12),                              # 생성질의+Q1 RRF 6 + 선택지별 1위 (≤12)
    _variant("ys_combo_med", retr="combo", top_k=12, solve_effort="medium"),
    # 12/02 방향 전환 (잘림 외 원인)
    _variant("ys_noctx", noctx=True),                                          # 검색 없이 low 풀이 (검색 기여 분리용)
    _variant("ys_fs3", fewshot=3),                                             # MMLU-Pro val CoT 예시 3개 (임베딩 최근접)
    _variant("ys_pot", pot=True),                                              # 숫자 선택지 문항: 풀이 + PoT 코드 실행 → 매핑되면 PoT 답 (≤4호출)
    _variant("ys_noctx_fs3", noctx=True, fewshot=3),
    _variant("ys_noctx_vote3", noctx=True, votes=3),                           # 검색 없이 3표 (self-consistency)
    _variant("ys_filter", filter=True),                                        # 검색 → 관련 청크만 남김(none) → 풀이 (≤4호출, CRAG식)
    _variant("ys_noctx_med", noctx=True, solve_effort="medium"),
    _variant("ys_noctx_sc", noctx=True, sc=True),                              # t=0 2표, 다르면 3표째 (강제 답변 포함, ≤5호출)
    # 12/02 오후: 두 표가 갈린 문항(≈16%)의 세 번째 호출만 바꾼다
    _variant("ys_sc_rag", noctx=True, sc=True, third="rag"),                   # 3번째: Q1 Dense Top5 컨텍스트로 풀이 (불확실할 때만 검색)
    _variant("ys_sc_optrag", noctx=True, sc=True, third="optrag"),             # 3번째: 두 후보 선택지별 근거 검색(각 2개)으로 풀이
    _variant("ys_sc_med", noctx=True, sc=True, third="med"),                   # 3번째: medium 풀이
    _variant("ys_sc_judge", noctx=True, sc=True, third="judge"),               # 3번째: 두 풀이 비교 판정 (USC)
    _variant("ys_sc_judge_ev", noctx=True, sc=True, third="judge_ev"),         # 3번째: 후보별 근거 + 두 풀이 비교 판정 (CRITIC+USC)
    _variant("ys_sc_perm", noctx=True, sc=True, perm=True),                    # 2·3번째 표는 선택지 순서를 바꿔서 (permutation SC)
    _variant("ys_noctx_re2", noctx=True, re2=True),                            # 문제 다시 읽기 (RE2)
    _variant("ys_noctx_fx", noctx=True, force_stop=True),                      # + 빈 본문(stop)도 강제 답변으로 복구
    _variant("ys_noctx_sc_fx", noctx=True, sc=True, force_stop=True),
    _variant("ys_repro_fx", force_stop=True),
    _variant("ys_sc5", noctx=True, sc=True, maxv=5),
    _variant("ys_noctx_sb", noctx=True, sb=True, force_stop=True),             # Step-Back + fx
    _variant("ys_noctx_re2_fx", noctx=True, re2=True, force_stop=True),        # RE2 + fx (1~2호출)
    _variant("ys_sc_re2_fx", noctx=True, sc=True, re2=True, force_stop=True),  # RE2 + 적응형 SC + fx (2~5호출)
    _variant("ys_sc_perm_fx", noctx=True, sc=True, perm=True, force_stop=True),  # 선택지 순서 바꾼 적응형 SC + fx
    _variant("ys_sc_perm_re2_fx", noctx=True, sc=True, perm=True, re2=True, force_stop=True),                           # 세 표가 모두 다르면 4·5번째 표 (≤5호출)
]
