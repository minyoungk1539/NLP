"""개선 실험 파이프라인 (설정 조합으로 변형을 만든다).

공식 연습 25문항 유형을 기준으로 설계했다:
- 이화(학칙): 단순 사실 / 여러 조문 비교 / 예외·조건 / 계산(두 사실 조합) / 부칙 / 개정 날짜 / 근거 없음
- MMLU-Pro: 지식 회상(고인류학 비중 큼) / 규칙 적용(윤리·형법·국제법) / 지문 독해 / 계산 / 이론 비교(모호성)

설정 키
  route          True면 학칙 문항(한글 또는 'Ewha' 언급)만 검색, 나머지는 검색 없이
  index          'ewha_fixed800'(baseline) | 'ewha_article'(조 단위 청킹)
  retrieval      'dense' | 'hybrid'(dense + BM25, RRF)
  choice_aware   True면 [본문] + [본문+선택지 i] 질의를 모두 검색해 합침 (임베딩만 추가, LLM 호출 0)
  top_k          컨텍스트 청크 수
  strict_ewha    학칙 문항에서 '학칙 근거 우선' 지시 + 근거 조문 인용 요구
  mmlu_cot       MMLU에서 단계적 추론 지시
  reasoning      {'ewha': 값, 'mmlu': 값} reasoning_effort
  votes          {'ewha': n, 'mmlu': n} 다수결 샘플 수 (n회 호출, 첫 번째는 temperature 0)
  repair_mode    'answer'(기본: 빈 본문을 보고 답 글자만) | 'rerun'(추론 없이 재풀이)
                 | 'reasoning'(잘린 숨은 추론 텍스트를 넘겨주고 결론만 받기)
  repair_each    True면 답이 없는 표마다(남은 호출 안에서) 복구해 표로 더한다
  concise        MMLU 프롬프트에 '추론을 짧게' 지시 (추론 토큰 잘림 줄이기)
  wiki           MMLU 문항에 위키백과(api.php) 발췌를 배경지식으로 붙인다 (dict: top_k 등)
"""
from __future__ import annotations

import re
from collections import Counter

import numpy as np

from .. import config
from ..answer import extract_letter
from ..bm25 import BM25, rrf
from ..embeddings import make_embedder
from ..index import VectorIndex, index_path, load_or_build
from ..parser import Question
from .base import Pipeline, Prediction

ANSWER_FORMAT = (
    "Your reply MUST end with one final line exactly like this: [ANSWER]: (C)\n"
    "- Square brackets around ANSWER, a colon, a space, then the letter inside round parentheses.\n"
    "- Use one of the valid letters only. Do not write the [ANSWER] tag anywhere else.\n"
    "- Always commit to exactly one option even when unsure; never answer 'none', 'X' or leave it blank."
)

REPAIR_REASONING_MSG = (
    "Your reasoning above was cut off by the length limit before you gave a final answer. "
    "Based on the analysis so far, decide now. Do not explain. "
    "Reply with only one line: [ANSWER]: (X) using the single most likely valid letter."
)

CONCISE_NOTE = (
    "\nBe efficient: decide quickly what is being tested, reason only as far as needed to separate the options, "
    "and do not re-check the same point repeatedly."
)

REPAIR_MSG = (
    "Your previous reply was cut off or did not end with a valid final answer. "
    "Do not explain. Reply with only one line: [ANSWER]: (X) using the single most likely valid letter."
)

SYS_EWHA = (
    "You answer multiple-choice questions about the Ewha Womans University regulations (이화여자대학교 학칙, as amended 2017-08-16). "
    "Excerpts from the regulations are provided. Base your answer on the excerpts, not on general knowledge about other universities. "
    "First quote the article/paragraph that decides the answer (e.g. 제26조⑥). Check every condition, exception (다만 …) and number "
    "against the options; for questions asking which option is NOT correct (아닌 것/않는 것), evaluate each option one by one. "
    "If the excerpts do not contain the needed rule, reason from the closest related provisions and choose the most plausible option. "
    "Write your reasoning in Korean or English, briefly.\n" + ANSWER_FORMAT
)

SYS_MMLU_DIRECT = (
    "You are an expert answering a multiple-choice exam question (law, psychology, business, philosophy, history/anthropology). "
    "Reason briefly, then give your final choice.\n" + ANSWER_FORMAT
)

SYS_MMLU_COT = (
    "You are an expert answering a multiple-choice exam question (law, psychology, business, philosophy, history/anthropology). "
    "Work step by step: (1) identify the key concept, rule or passage detail being tested; "
    "(2) if it is a calculation, compute carefully and show the numbers; "
    "(3) eliminate wrong options with a short reason each; (4) pick the single best option. "
    "Watch for qualifiers such as NOT, EXCEPT, least, best, most likely.\n" + ANSWER_FORMAT
)

_EWHA_HINT_RE = re.compile(r"[가-힣]|\bEwha\b", re.IGNORECASE)


def is_ewha(q: Question) -> bool:
    return bool(_EWHA_HINT_RE.search(q.stem))


def format_context(hits) -> str:
    parts = []
    for h in hits:
        c = h.chunk
        pages = f"p.{c.page_start}" if c.page_start == c.page_end else f"p.{c.page_start}-{c.page_end}"
        parts.append(f"[{h.rank}] ({pages})\n{c.text}")
    return "\n\n".join(parts)


def user_msg(q: Question, hits=None, background: str | None = None) -> str:
    ctx = f"Regulation excerpts:\n{format_context(hits)}\n\n" if hits else ""
    if background:
        ctx += ("Background from Wikipedia (may be incomplete or irrelevant; use it only if it helps, "
                f"and rely on your own expertise otherwise):\n{background}\n\n")
    return f"{ctx}Question:\n{q.render()}\n\nValid letters: {', '.join(q.letters)}"


def _thought_block(reasoning: str | None, out: str) -> str:
    text = (reasoning or "").strip() or (out or "").strip()
    if len(text) > 12000:                                   # 앞부분(문제 파악) + 뒷부분(최근 판단)
        text = text[:2000] + "\n...(omitted)...\n" + text[-10000:]
    return "(My unfinished reasoning, cut off by the length limit)\n" + text


# ── 표마다 설정을 달리하는 MMLU 풀이 (v15~) ──
SHORTLIST_SYS = (
    "You are an expert test taker. Read the multiple-choice question and eliminate clearly wrong options. "
    "Do not solve it in detail. Reply with one line only, exactly in this form: SHORTLIST: (X), (Y), (Z) "
    "listing the {k} most plausible options, most likely first."
)


def render_options(stem: str, opts: list[tuple[str, str]]) -> str:
    return stem + "\n" + "\n".join(f"({l}) {t}" for l, t in opts)


def mmlu_user(stem: str, opts: list[tuple[str, str]]) -> str:
    return f"Question:\n{render_options(stem, opts)}\n\nValid letters: {', '.join(l for l, _ in opts)}"


def permute(opts: list[tuple[str, str]], seed: str) -> tuple[list[tuple[str, str]], dict]:
    """선택지 순서를 섞고 A,B,C..로 다시 붙인다. 반환: (새 선택지, 새 글자→원래 글자)."""
    import random
    order = list(range(len(opts)))
    random.Random(seed).shuffle(order)
    new, back = [], {}
    for i, j in enumerate(order):
        nl = "ABCDEFGHIJ"[i]
        new.append((nl, opts[j][1]))
        back[nl] = opts[j][0]
    return new, back


class _Hit:
    def __init__(self, chunk, score, rank):
        self.chunk, self.score, self.rank = chunk, score, rank

    def brief(self):
        return {"chunk_id": self.chunk.chunk_id, "pages": [self.chunk.page_start, self.chunk.page_end],
                "score": round(float(self.score), 4)}


class ImprovedRAG(Pipeline):
    name = "improved"
    CFG: dict = dict(route=True, index="ewha_fixed800", retrieval="dense", choice_aware=False, top_k=5,
                     strict_ewha=False, mmlu_cot=False, reasoning={}, votes={}, max_tokens=None)

    def setup(self) -> None:
        self.cfg = dict(ImprovedRAG.CFG, **type(self).CFG)
        mock = getattr(self.args, "mock", False)
        self.embedder = make_embedder(mock)
        name = self.cfg["index"]
        if mock:
            name = "mock_" + name
        if self.cfg["index"].startswith("ewha_article"):
            if (index_path(name) / "meta.json").exists():
                self.index = VectorIndex.load(index_path(name))
            else:
                from ..corpus_article import build_article_index
                print(f"[index] '{name}' 조 단위 인덱스 생성 중...")
                self.index = build_article_index(name, self.embedder)
        else:
            self.index = load_or_build(name, self.embedder)
        self.bm25 = BM25([c.text for c in self.index.chunks]) if self.cfg["retrieval"] == "hybrid" else None
        self.wiki = None
        if self.cfg.get("wiki") and not mock:
            from ..wiki import WikiRetriever
            self.wiki = WikiRetriever(self.embedder, **self.cfg["wiki"])

    def describe(self) -> dict:
        return {"cfg": self.cfg, "index_meta": self.index.meta}

    # ── 검색 ──
    def retrieve(self, q: Question):
        k = self.cfg["top_k"]
        queries = [q.render()]
        if self.cfg["choice_aware"]:
            queries = [q.stem] + [f"{q.stem}\n{opt}" for opt in q.options.values()]
        qvecs = self.embedder.embed_queries(queries)
        sims = self.index.vectors @ qvecs.T                       # (N, n_queries)
        depth = max(k * 3, 20)
        rankings = [list(np.argsort(-sims[:, j])[:depth]) for j in range(sims.shape[1])]
        if self.bm25 is not None:
            for qtext in queries:
                s = np.array(self.bm25.scores(qtext))
                rankings.append(list(np.argsort(-s)[:depth]))
        if len(rankings) == 1:
            fused = [(i, float(sims[i, 0])) for i in rankings[0]]
        else:
            fused = rrf(rankings)
        return [_Hit(self.index.chunks[i], s, r + 1) for r, (i, s) in enumerate(fused[:k])]

    # ── 생성 ──
    def _ask(self, llm, system, user, n_votes, reasoning, letters):
        params = {}
        if reasoning:
            params["reasoning_effort"] = reasoning
        params["max_tokens"] = self.cfg.get("max_tokens") or 2048      # baseline 1024에서 계산 문항이 잘림
        base = [{"role": "system", "content": system}, {"role": "user", "content": user}]
        outs, votes, failed = [], [], []
        for i in range(max(1, n_votes)):
            if llm.remaining <= 0:
                break
            p = dict(params)
            if i > 0:
                p["temperature"] = 0.7
            out = llm.chat(base, tag=f"answer{i}", **p)
            rec = llm.last
            letter, method = extract_letter(out, letters)
            outs.append((out, method))
            if letter:
                votes.append(letter)
            else:
                failed.append((out, getattr(rec, "reasoning", None)))
        if failed and self.cfg.get("repair_mode") == "reasoning":
            # 숨은 추론이 토큰 상한에서 잘려 본문이 빈 경우: 잘린 추론을 넘겨주고 결론(답 글자)만 받는다
            targets = failed if self.cfg.get("repair_each") else (failed[:1] if not votes else [])
            repaired = []
            for out, rsn in targets:
                if llm.remaining <= 0:
                    break
                r = llm.chat(base + [{"role": "assistant", "content": _thought_block(rsn, out)},
                                     {"role": "user", "content": REPAIR_REASONING_MSG}],
                             tag="repair_r", max_tokens=128, reasoning_effort="none", temperature=0.0)
                letter, _ = extract_letter(r, letters)
                if letter:
                    votes.append(letter)
                    repaired.append(letter)
            if not votes:
                return None, outs[0][0] if outs else "", "none", {"repaired": repaired}
            counts = Counter(votes)
            best = max(counts.items(), key=lambda kv: (kv[1], -votes.index(kv[0])))[0]
            method = outs[0][1] if outs[0][1] else "repair_reasoning"
            return best, outs[0][0], method, {"votes": votes, "repaired": repaired}
        if not votes and outs and llm.remaining > 0 and self.cfg.get("repair_mode") == "rerun":
            # 추론이 토큰 상한에서 잘린 경우: 추론 없이 처음부터 다시 푼다 (답 글자만 받는 복구보다 정확)
            out = llm.chat([{"role": "system", "content": system}, {"role": "user", "content": user}],
                           tag="rerun", reasoning_effort="none", max_tokens=2048, temperature=0.0)
            letter, method = extract_letter(out, letters)
            if letter:
                return letter, outs[0][0][-1500:] + "\n--- rerun (no reasoning) ---\n" + out, "rerun_" + method, {"rerun": True}
            outs = [(out, method)] + outs
        if not votes and outs and llm.remaining > 0 and self.cfg.get("repair", True):
            # 답이 잘렸거나 답을 거부한 경우: 남은 호출 1회로 최종 답만 다시 받는다
            out = llm.chat([
                {"role": "system", "content": system},
                {"role": "user", "content": user},
                {"role": "assistant", "content": outs[0][0][-3000:]},
                {"role": "user", "content": REPAIR_MSG},
            ], tag="repair", max_tokens=64, reasoning_effort="none", temperature=0.0)
            letter, method = extract_letter(out, letters)
            if letter:
                return letter, outs[0][0] + "\n--- repair ---\n" + out, "repair_" + method, {"repaired": True}
        if not votes:
            return None, outs[0][0] if outs else "", "none", {}
        counts = Counter(votes)
        best = max(counts.items(), key=lambda kv: (kv[1], -votes.index(kv[0])))[0]   # 동률이면 먼저 나온 답
        first_out, first_method = outs[0]
        return best, first_out, first_method, {"votes": votes} if n_votes > 1 else {}

    def _ask_plan(self, llm, system, q, plan):
        """plan: [{'effort':..., 'temperature':..., 'perm':bool}, ...]. 표마다 다른 추론 강도·선택지 순서."""
        opts = list(q.options.items()) if q.options else [(l, "") for l in q.letters]
        extra = {}
        k = self.cfg.get("shortlist")
        if k and len(opts) > k + 1 and llm.remaining > len(plan):
            out = llm.chat([{"role": "system", "content": SHORTLIST_SYS.format(k=k)},
                            {"role": "user", "content": mmlu_user(q.stem, opts)}],
                           tag="shortlist", reasoning_effort="none", max_tokens=256, temperature=0.0)
            m = re.search(r"SHORTLIST\s*:?(.*)", out or "", re.I | re.S)
            picked = list(dict.fromkeys(re.findall(r"\(?\b([A-J])\b\)?", m.group(1)) if m else []))
            picked = [l for l in picked if l in q.options][:k]
            extra["shortlist"] = picked
            if len(picked) >= 2:
                opts = [(l, q.options[l]) for l in q.options if l in picked]
        votes, outs = [], []
        for i, v in enumerate(plan):
            if llm.remaining <= 0:
                break
            cur, back = (permute(opts, f"{q.qid}-{i}") if v.get("perm") else (opts, {l: l for l, _ in opts}))
            params = {"max_tokens": self.cfg.get("max_tokens") or 4096, "temperature": v.get("temperature", 0.0)}
            if v.get("effort"):
                params["reasoning_effort"] = v["effort"]
            user = mmlu_user(q.stem, cur)
            out = llm.chat([{"role": "system", "content": system}, {"role": "user", "content": user}],
                           tag=f"answer{i}", **params)
            letter, method = extract_letter(out, [l for l, _ in cur])
            outs.append((out, method, user))
            if letter:
                votes.append(back[letter])
        if not votes and outs and llm.remaining > 0:
            out0, _, user0 = outs[0]
            r = llm.chat([{"role": "system", "content": system}, {"role": "user", "content": user0},
                          {"role": "assistant", "content": out0[-3000:]}, {"role": "user", "content": REPAIR_MSG}],
                         tag="repair", max_tokens=64, reasoning_effort="none", temperature=0.0)
            letter, _ = extract_letter(r, [l for l, _ in opts])
            if letter:
                extra["repaired"] = True
                return letter, outs[0][0] + "\n--- repair ---\n" + r, "repair", extra
        if not votes:
            return None, outs[0][0] if outs else "", "none", extra
        counts = Counter(votes)
        best = max(counts.items(), key=lambda kv: (kv[1], -votes.index(kv[0])))[0]
        extra["votes"] = votes
        return best, outs[0][0], outs[0][1] or "vote", extra

    def predict(self, q, llm) -> Prediction:
        ewha = is_ewha(q)
        dom = "ewha" if ewha else "mmlu"
        use_rag = ewha or not self.cfg["route"]
        hits = self.retrieve(q) if use_rag else None

        if ewha:
            system = SYS_EWHA if self.cfg["strict_ewha"] else (
                "You are a careful expert who answers multiple-choice questions. You are given passages retrieved from the "
                "Ewha Womans University regulations (이화여자대학교 학칙). Use them when relevant. Reason briefly.\n" + ANSWER_FORMAT)
        else:
            system = SYS_MMLU_COT if self.cfg["mmlu_cot"] else SYS_MMLU_DIRECT
            if self.cfg.get("concise"):
                system = system.replace("\nYour reply MUST", CONCISE_NOTE + "\nYour reply MUST", 1)

        background, wiki_hits = None, None
        if not ewha and self.wiki is not None:
            try:
                background, wiki_hits = self.wiki.background(q)
            except Exception as e:                 # 위키 오류로 문항을 잃지 않도록 배경 없이 진행 (info에 기록)
                wiki_hits = [{"error": repr(e)[:200]}]

        if not ewha and self.cfg.get("plan"):
            letter, out, method, extra = self._ask_plan(llm, system, q, self.cfg["plan"])
            return Prediction(letter, out, method, {"route": dom, **extra})

        letter, out, method, extra = self._ask(
            llm, system, user_msg(q, hits, background),
            n_votes=self.cfg["votes"].get(dom, 1), reasoning=self.cfg["reasoning"].get(dom), letters=q.letters)
        info = {"route": dom, **extra}
        if hits is not None:
            info["retrieved"] = [h.brief() for h in hits]
        if wiki_hits:
            info["wiki"] = wiki_hits
        return Prediction(letter, out, method, info)


# ── 실험 변형 (하나씩 쌓아 올리는 순서) ─────────────────────────────
def _variant(name: str, **cfg):
    return type(f"V_{name}", (ImprovedRAG,), {"name": name, "CFG": cfg})


VARIANTS = [
    _variant("v1_route", route=True),                                                    # E1 라우팅 + 형식 강화
    _variant("v2_article", route=True, index="ewha_article", top_k=8),                            # E2 조 단위 청킹
    _variant("v3_hybrid", route=True, index="ewha_article", retrieval="hybrid", top_k=8),         # E3 BM25 하이브리드
    _variant("v4_choice", route=True, index="ewha_article", retrieval="hybrid", choice_aware=True, top_k=8),   # E4 선택지별 검색
    _variant("v5_strict", route=True, index="ewha_article", retrieval="hybrid", top_k=8,
             strict_ewha=True, mmlu_cot=True),                                           # E5 유형별 프롬프트
]

_BEST_RETRIEVAL = dict(route=True, index="ewha_article", retrieval="hybrid", top_k=8, strict_ewha=True)
VARIANTS += [
    _variant("v6_reason_low", **_BEST_RETRIEVAL, mmlu_cot=True, reasoning={"mmlu": "low", "ewha": "low"}),    # E6 추론 강도
    _variant("v6_low_4k", **_BEST_RETRIEVAL, mmlu_cot=True, reasoning={"mmlu": "low", "ewha": "low"},
             max_tokens=4096),        # v6_reason_low에서 1/3이 2048 토큰에 잘림 → 규칙 상한까지
    _variant("v6_reason_med", **_BEST_RETRIEVAL, mmlu_cot=True, reasoning={"mmlu": "medium", "ewha": "medium"},
             max_tokens=4096),
    _variant("v8_med_rerun", **_BEST_RETRIEVAL, mmlu_cot=True, reasoning={"mmlu": "medium", "ewha": "medium"},
             max_tokens=4096, repair_mode="rerun"),   # 추론 잘림 → 추론 없이 재풀이
    _variant("v8_low_rerun", **_BEST_RETRIEVAL, mmlu_cot=True, reasoning={"mmlu": "low", "ewha": "low"},
             max_tokens=4096, repair_mode="rerun"),
    _variant("v9_med_vote3", **_BEST_RETRIEVAL, mmlu_cot=True, reasoning={"mmlu": "medium", "ewha": "medium"},
             max_tokens=4096, votes={"mmlu": 3}),     # 추론 medium + MMLU 다수결 3표 (잘린 표는 빼고 집계)
    _variant("v7_vote3", **_BEST_RETRIEVAL, mmlu_cot=True, votes={"mmlu": 3}),                               # E7 다수결
    _variant("v7_vote5", **_BEST_RETRIEVAL, mmlu_cot=True, votes={"mmlu": 5}, repair=False),
]

# ── 2일차: 추론 잘림 대응 · 위키백과 ──
_V9 = dict(**_BEST_RETRIEVAL, mmlu_cot=True, reasoning={"mmlu": "medium", "ewha": "medium"}, max_tokens=4096)
VARIANTS += [
    _variant("v10_rrepair", **_V9, votes={"mmlu": 3}, repair_mode="reasoning", repair_each=True),   # 잘린 표마다 추론 넘겨 복구
    _variant("v10_rrepair1", **_V9, votes={"mmlu": 3}, repair_mode="reasoning"),                     # 표가 하나도 없을 때만
    _variant("v11_concise", **_V9, votes={"mmlu": 3}, repair_mode="reasoning", repair_each=True, concise=True),
    _variant("v12_wiki", **_V9, votes={"mmlu": 3}, repair_mode="reasoning", repair_each=True, wiki={"top_k": 4}),
    _variant("v14_table", **dict(_V9, index="ewha_article2"), votes={"mmlu": 3}),      # v9 + 1981 부칙 성적점 표 복원
    _variant("v13_vote4", **_V9, votes={"mmlu": 4}, repair_mode="reasoning", repair_each=True),
]

# ── 3일차: 표 구성 실험 (mmlu_val 300문항 기준) ──
_MED, _LOW = "medium", "low"
VARIANTS += [
    _variant("v15_mix", **_V9, plan=[{"effort": _MED, "temperature": 0.0},
                                     {"effort": _LOW, "temperature": 0.7}, {"effort": _LOW, "temperature": 0.7}]),
    _variant("v16_perm", **_V9, plan=[{"effort": _MED, "temperature": 0.0},
                                      {"effort": _MED, "temperature": 0.7, "perm": True},
                                      {"effort": _MED, "temperature": 0.7, "perm": True}]),
    _variant("v17_shortlist", **_V9, shortlist=3, plan=[{"effort": _MED, "temperature": 0.0},
                                                        {"effort": _MED, "temperature": 0.7},
                                                        {"effort": _MED, "temperature": 0.7}]),
]
