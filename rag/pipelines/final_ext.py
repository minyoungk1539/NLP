"""final_ext: final의 전문지식(MMLU) 경로에 윤서의 외부 코퍼스(Corpus v1) Top-5를 Context로 붙인 판.

학칙 경로: final과 완전히 같다 (predict를 고치지 않고 그대로 물려받는다. 검색·라우팅·xref·3회 다수결 모두 동일).
전문지식 경로 (final.predict가 부르는 solve_general만 바꿨다)
  검색  : 문제 원문(q.render() = 질문 + 전체 선택지)을 solar-embedding-2-query로 임베딩해 index/ext_v1에서 Top-5.
          라우팅 때 이미 같은 문자열을 임베딩했으므로 임베더 캐시에서 꺼낸다 (API 추가 호출 없음).
          검색어 생성 LLM 호출은 쓰지 않는다.
  1차 reason : SYSTEM_GENERAL_EXT + BRIEF_THINKING, Context + 문제, reason_params (low, 4096, temp 0)
  2차 cont   : 답이 없고 reasoning이 있으면, gen_hybrid_cont와 같은 이어받기 지시(CONT_INSTRUCTION, <interrupted_analysis>)에
               같은 Context를 앞에 붙여서. SYSTEM_GENERAL_EXT, cont_params (none, 4096, temp 0)
  3차 plain  : 그래도 없으면 Context + 문제로 한 번 더 (SYSTEM_GENERAL_EXT, plain_params: none, 4096, temp 0)
  → 전문지식 문항은 최대 3회, 학칙 문항은 final과 같이 최대 4회. 모든 호출 max_tokens 4096.

외부 인덱스: index/ext_v1 = chroma_db/external_corpus(27,930청크, 299문서)를 scripts/chroma_to_index.py로 옮긴 것
  (chromadb 1.5.9가 Windows에서 이 DB의 벡터를 읽다 죽어서, 같은 벡터를 이 프로젝트의 VectorIndex 형식으로 옮겼다).
  벡터 길이가 1 ± 1.2e-7이라 내적 = cosine (윤서의 exact cosine 검색과 같은 순위).
  --mock에서는 1024차원 해시 임베딩으로 검색한다 (배관 시험용, 순위는 의미 없음).

기록: pred.info["ext_retrieved"] = [{rank, chunk_id, title, score}] (5개),
      + gen_hybrid_cont와 같은 solve_route / reason_finish_reason / reasoning_chars / votes / used_plain
"""
from __future__ import annotations

from pathlib import Path

from .. import config
from ..answer import extract_letter
from ..embeddings import MockEmbedder
from ..index import VectorIndex
from .base import Prediction
from .final import Final
from .gen_hybrid_cont import CONT_INSTRUCTION
from .mmlu_exp import BRIEF_THINKING, SYSTEM_GENERAL, _user

EXT_INDEX = "ext_v1"
EXT_TOP_K = 5

SYSTEM_GENERAL_EXT = (
    SYSTEM_GENERAL
    + "\nYou are also given reference passages retrieved from Wikipedia articles and open university textbooks. "
    "They may or may not be relevant. Use them only when they actually help; otherwise rely on your own knowledge."
)


def ext_context(hits) -> str:
    return "\n\n".join(f"[{h.rank}] {h.chunk.meta.get('title', '')}\n{h.chunk.text}" for h in hits)


def ext_user(q, hits) -> str:
    return f"Reference passages:\n{ext_context(hits)}\n\n{_user(q)}"


def ext_cont_user(q, hits, reasoning: str) -> str:
    return f"{ext_user(q, hits)}\n\n{CONT_INSTRUCTION}\n\n<interrupted_analysis>\n{reasoning}\n</interrupted_analysis>"


class FinalExt(Final):
    name = "final_ext"
    ext_index_name = EXT_INDEX
    ext_top_k = EXT_TOP_K

    def setup(self) -> None:
        super().setup()
        path = Path(config.INDEX_DIR) / self.ext_index_name
        if not (path / "vectors.npy").exists():
            raise SystemExit(f"{path}가 없다. scripts/chroma_to_index.py --collection external_corpus --out {path} 로 만든다.")
        self.ext_index = VectorIndex.load(path)
        mock = getattr(self.args, "mock", False)
        self.ext_embedder = MockEmbedder(self.ext_index.vectors.shape[1]) if mock else self.embedder

    def describe(self) -> dict:
        return {**super().describe(), "general_solver": "gen_hybrid_cont + external Top-5",
                "ext_index": self.ext_index_name, "ext_top_k": self.ext_top_k,
                "ext_index_meta": self.ext_index.meta, "ext_query": "q.render() (no query-generation call)"}

    def ext_search(self, q):
        qvec = self.ext_embedder.embed_queries([q.render()])[0]       # 실제 실행: 라우팅 때의 캐시 그대로
        return self.ext_index.search(qvec, self.ext_top_k)

    def solve_general(self, q, llm) -> Prediction:
        hits = self.ext_search(q)
        info = {"solve_route": "none", "reason_finish_reason": None, "reasoning_chars": None,
                "votes": [], "used_plain": False,
                "ext_retrieved": [{"rank": h.rank, "chunk_id": h.chunk.chunk_id, "title": h.chunk.meta.get("title"),
                                   "score": round(h.score, 4)} for h in hits]}

        # 1차: 추론 low + Context
        out = llm.chat([{"role": "system", "content": SYSTEM_GENERAL_EXT + BRIEF_THINKING},
                        {"role": "user", "content": ext_user(q, hits)}], tag="reason1", **self.reason_params)
        reasoning = getattr(llm, "last_reasoning", None)
        finish = getattr(llm, "last_finish_reason", None)
        info.update(reason_finish_reason=finish, reasoning_chars=None if reasoning is None else len(reasoning))
        letter, _ = extract_letter(out, q.letters)
        if letter:
            return self._done(letter, out, "reason", info)

        # 2차: cont 이어받기 + 같은 Context
        if reasoning and reasoning.strip() and llm.remaining > 0:
            out = llm.chat([{"role": "system", "content": SYSTEM_GENERAL_EXT},
                            {"role": "user", "content": ext_cont_user(q, hits, reasoning)}], tag="cont",
                           **self.cont_params)
            letter, _ = extract_letter(out, q.letters)
            if letter:
                return self._done(letter, out, "cont", info)

        # 3차: plain retry + 같은 Context
        if llm.remaining > 0:
            info["used_plain"] = True
            out = llm.chat([{"role": "system", "content": SYSTEM_GENERAL_EXT},
                            {"role": "user", "content": ext_user(q, hits)}], tag="plain", **self.plain_params)
            letter, _ = extract_letter(out, q.letters)
            if letter:
                return self._done(letter, out, "plain", info)
        return Prediction(None, out, "none", info=info)
