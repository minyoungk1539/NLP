"""과제 규칙 상수·Baseline v0 설정·경로. 규칙에 묶인 값과 Baseline 설정은 여기서만 바꾼다.

규칙 원문: docs/NLP___RAG_Project.pdf (요약은 CLAUDE.md). Baseline v0 설정을 바꾸려면 사용자 승인이 필요하다.
"""
from __future__ import annotations

import os
from pathlib import Path

# ── 경로 ─────────────────────────────────────────────────────────────
ROOT = Path(__file__).resolve().parent.parent          # 프로젝트 루트
DATA_DIR = ROOT / "data"
DEV_DIR = DATA_DIR / "dev"
INDEX_DIR = ROOT / "index"
RUNS_DIR = ROOT / "runs"
EWHA_PDF = DATA_DIR / "ewha.pdf"
CHROMA_DIR = ROOT / "chroma_db"

# ── Upstage API (과제 규칙) ───────────────────────────────────────────
BASE_URL = "https://api.upstage.ai/v1"
CHAT_MODEL = "solar-mini4-260922"          # 규칙: 모든 생성·보조 LLM 호출에 이 모델만 허용
EMBED_PASSAGE_MODEL = "solar-embedding-2-passage"
EMBED_QUERY_MODEL = "solar-embedding-2-query"

MAX_CALLS_PER_QUESTION = 5                 # 규칙: 문항당 LLM 호출 최대 5회 (임베딩·검색 제외)
MAX_TOKENS_LIMIT = 4096                    # 규칙: max_tokens ≤ 4096 (reasoning 토큰 포함)

# ── Baseline v0 생성 파라미터 (LLM 1회 호출) ──────────────────────────
DEFAULT_GEN_PARAMS = {
    "temperature": 0.0,
    "max_tokens": 4096,
    "reasoning_effort": "none",            # native reasoning 비활성화. 모델이 거부하면 오류로 멈춘다 (llm.py)
}

# ── Baseline v0 검색·라우팅 ──────────────────────────────────────────
EWHA_COLLECTION = "ewha_fixed800"          # chroma_db/ 학칙 컬렉션 (index/ewha_fixed800을 옮긴 것, 75청크)
EXT_COLLECTION = "external_corpus"         # chroma_db/ 외부 Corpus 컬렉션 (현재 활성 v6-pure2 = ext-d61ec9ca52, 299문서·27,930청크)
DEFAULT_INDEX = "ewha_fixed800"            # scripts/build_index.py·chroma_migrate.py 기본 인덱스 이름
DEFAULT_CHUNK_SIZE = 800                   # 학칙·외부 Corpus 모두 순수 고정 길이 800자 (rag.corpus.chunk_fixed, 경계 무시)
DEFAULT_CHUNK_OVERLAP = 150                # 겹침 150자 → stride 650
DEFAULT_TOP_K = 5                          # 두 DB 모두 cosine Top-5
ROUTE_THRESHOLD = 0.50                     # 학칙 Top-1 cosine ≥ 0.50이면 학칙 경로


def get_api_key() -> str:
    """프로젝트 루트 .env 또는 환경변수에서 UPSTAGE_API_KEY를 읽는다 (값은 출력하지 않는다)."""
    try:
        from dotenv import load_dotenv
        load_dotenv(ROOT / ".env")
    except ImportError:
        pass
    key = os.getenv("UPSTAGE_API_KEY", "").strip()
    if not key:
        raise SystemExit(
            "UPSTAGE_API_KEY가 없습니다. 프로젝트 루트에 .env 파일을 만들고 "
            "UPSTAGE_API_KEY=... 를 넣으세요 (.env.example 참고). "
            "API 없이 배관만 시험하려면 --mock 으로 실행하세요."
        )
    return key
