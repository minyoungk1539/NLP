"""외부 자료 관리: 권리 검토 → 원본 보관 → 출처 기록 → 변경 이력 → Chroma 동기화 → 업로드 준비 → 감사.

모든 외부 자료는 이 모듈(명령은 scripts/corpus.py)을 거쳐서만 Corpus에 들어간다. 운영 규칙:
  1. 원본은 corpus/raw_sources/에 보관하고 지우지 않는다. 삭제·교체해도 이전 판 원본과 기록은 남는다.
  2. rights_status가 approved인 자료만 청킹·임베딩한다. pending_review·on_hold 자료는 인덱싱하지 않는다.
  3. approved는 권리 항목 8개가 모두 confirmed(또는 not_applicable)이고, 원본 재공유가 가능하고,
     원 출처 URL·수집 날짜가 있을 때만 가능하다. 교수님 규정상 사용한 외부 원본은 채점자에게 공유해야 하므로
     공유할 수 없는 자료는 쓸 수 없다.
  4. 추가할 때 평가 문항(dev·test 샘플)과 겹치는지 자동 검사하고, 겹치면 on_hold로 보류한다.
  5. 모든 변경은 changelog.csv에 한 줄씩 덧붙인다 (지우지 않음).
  6. 동기화 후 Corpus 버전(ext-xxxxxxxxxx)을 계산하고, 임베딩 스냅샷을 저장한다 (API 없이 복원용).
  7. 확인되지 않은 값은 추정해서 채우지 않고 unknown / pending_review로 둔다.
"""
from __future__ import annotations

import csv
import hashlib
import json
import os
import platform
import re
import shutil
import sys
import time
import unicodedata
import urllib.parse
import urllib.request
from importlib import metadata as importlib_metadata
from pathlib import Path

import numpy as np

from . import config
from .chroma_store import get_all

ROOT = config.ROOT
CORPUS = ROOT / "corpus"
UNKNOWN = {"", "unknown", "pending_review", None}

MANIFEST_COLS = [
    # A. 자료 식별
    "source_id", "category", "file_name", "title", "author_organization", "domain", "document_type",
    "version_revision",
    # B. 출처·수집
    "original_url", "retrieval_date", "retrieval_method", "raw_file_path", "file_hash", "selection_basis",
    # C. 저작권·사용 권한
    "license_name", "license_version", "license_url", "license_evidence", "attribution_requirements",
    "commercial_restrictions", "modification_restrictions", "redistribution_permission", "ai_usage_restrictions",
    "rights_status", "rights_basis", "rights_reviewed_at", "integrity_flag",
    # D. RAG 처리 이력
    "ingestion_status", "chunk_count", "embedding_model", "chunker", "collection_name", "indexed_at", "active",
    "corpus_version", "notes",
]
RIGHTS_COLS = ["source_id", "version", "item", "item_label", "verdict", "finding", "evidence", "decided_by",
               "decided_at"]
CHANGELOG_COLS = ["timestamp", "action", "source_id", "version", "file_hash", "actor", "details", "corpus_version"]
VERSION_COLS = ["source_id", "version", "raw_file_path", "file_hash", "retrieval_date", "recorded_at", "kind"]
RIGHT_ITEMS = [
    ("view", "원문 열람 허용"),
    ("store_index", "로컬 저장·검색 인덱싱"),
    ("extract_chunk", "텍스트 추출·청킹(가공)"),
    ("ai_rag", "RAG·생성형 AI 활용 제한 여부"),
    ("redistribute_raw", "원본을 채점자에게 다운로드 가능하게 공유"),
    ("share_modified", "가공 텍스트(청크·인덱스) 공유 조건"),
    ("license_conditions", "저작자 표시·비상업·동일조건 등 조건"),
    ("embedded_media", "이미지·표·삽화·인용문의 별도 저작권"),
]
OK_VERDICTS = {"confirmed", "not_applicable"}
VERDICTS = {"confirmed": "확인됨", "not_applicable": "해당 없음", "needs_review": "추가 확인 필요", "not_allowed": "불가"}
EVAL_FILES = ["data/test_samples.csv", "data/test_samples_students.csv", "data/dev/dev_all.csv",
              "data/dev/dev_ewha.csv", "data/dev/dev_mmlu.csv", "data/dev/dev_official.csv"]
# Dev set 이전 판(data/dev/versions/*/)도 평가 문항이다 → 겹침·해시 검사 대상에 넣는다 (2026-11-26 Dev v1부터)
EVAL_FILES += sorted(str(p_.relative_to(ROOT)) for p_ in (ROOT / "data" / "dev" / "versions").glob("*/dev_*.csv"))
COURSE_PDF = "docs/NLP___RAG_Project.pdf"
CLOUD_BEGIN, CLOUD_END = "<!-- CLOUD_URL -->", "<!-- /CLOUD_URL -->"
SRC_BEGIN, SRC_END = "<!-- SOURCES:BEGIN (scripts/corpus.py가 자동 갱신) -->", "<!-- SOURCES:END -->"

DEFAULT_CONFIG = {
    "collection": "external_corpus",
    "db_path": "chroma_db",
    "distance": "cosine",
    "chunker": {"type": "fixed_pure", "size": config.DEFAULT_CHUNK_SIZE, "overlap": config.DEFAULT_CHUNK_OVERLAP,
                "stride": config.DEFAULT_CHUNK_SIZE - config.DEFAULT_CHUNK_OVERLAP,
                "function": "rag.corpus.chunk_fixed (순수 고정 길이, 경계 무시)"},
    "embedding": {"model_id": "solar-embedding-2", "passage_model": config.EMBED_PASSAGE_MODEL,
                  "query_model": config.EMBED_QUERY_MODEL, "normalize": "none (Upstage 원본 벡터, cosine 거리)"},
    "wikipedia_api": "https://en.wikipedia.org/w/api.php",
    "user_agent": "NLP-course-RAG-bot/0.1",
    "user_agent_contact": "",
    "request_interval_s": 1.0,
}

EVIDENCE_SOURCES = {
    "wikipedia_siteinfo_rightsinfo.json": ("en.wikipedia.org", {"action": "query", "meta": "siteinfo",
                                                                "siprop": "rightsinfo|general"}),
    "wikipedia_copyrights_policy.json": ("en.wikipedia.org", {"action": "parse", "page": "Wikipedia:Copyrights",
                                                              "prop": "wikitext"}),
    "wikipedia_reusing_content.json": ("en.wikipedia.org", {"action": "parse", "prop": "wikitext",
                                                            "page": "Wikipedia:Reusing Wikipedia content"}),
    "wikimedia_terms_of_use.json": ("foundation.wikimedia.org", {"action": "parse", "page": "Policy:Terms of Use",
                                                                 "prop": "wikitext"}),
    "wikimedia_user_agent_policy.json": ("foundation.wikimedia.org", {
        "action": "parse", "page": "Policy:Wikimedia Foundation User-Agent Policy", "prop": "wikitext"}),
    "mediawiki_api_etiquette.json": ("www.mediawiki.org", {"action": "parse", "page": "API:Etiquette",
                                                           "prop": "wikitext"}),
    "cc_by-sa_4.0_deed.html": "https://creativecommons.org/licenses/by-sa/4.0/",
    "cc_by-sa_4.0_legalcode.html": "https://creativecommons.org/licenses/by-sa/4.0/legalcode.en",
}

WIKI_POLICY = {
    "enabled": False,
    "signed_off_by": "",
    "signed_off_at": "",
    "applies_to": "corpus.py add-wiki 로 en.wikipedia.org/w/api.php에서 받은 문서 본문(prop=extracts, explaintext)",
    "expected_license_url_prefix": "https://creativecommons.org/licenses/by-sa/4.0",
    "license_name": "CC BY-SA",
    "license_version": "4.0",
    "license_url": "https://creativecommons.org/licenses/by-sa/4.0/",
    "license_evidence": ("API 응답 query.rightsinfo (문서마다 원본 JSON에 같이 저장) + rights_evidence/"
                         "wikipedia_siteinfo_rightsinfo.json, wikipedia_copyrights_policy.json, "
                         "wikipedia_reusing_content.json, wikimedia_terms_of_use.json, cc_by-sa_4.0_deed.html, "
                         "cc_by-sa_4.0_legalcode.html"),
    "attribution_requirements": ("문서 URL(하이퍼링크)로 저자 표시, 라이선스 링크, 변경 사실 표시 "
                                 "(Wikipedia:Reusing Wikipedia content 'Attribution' a항, CC BY-SA 4.0 deed)"),
    "commercial_restrictions": "없음 (CC BY-SA 4.0 deed: 'for any purpose, even commercially')",
    "modification_restrictions": ("변경 사실 표시. 가공물을 공유할 때는 CC BY-SA 4.0(이상)으로 공유 "
                                  "(Copyleft/Share Alike, Indicate changes)"),
    "redistribution_permission": "yes_with_conditions",
    "ai_usage_restrictions": ("라이선스(deed·legalcode)와 Wikimedia 이용약관에서 AI·머신러닝 관련 조항을 찾지 못함 "
                              "(2026-11-24 검색). 법적 판단은 아님"),
    "notes": ("위키백과 본문은 CC BY-SA 4.0과 GFDL 이중 라이선스이고 이용약관상 둘 중 하나만 따라도 된다 → CC BY-SA 4.0을 "
              "따른다. 일부 텍스트는 CC BY-SA로만 제공된다 (Wikipedia:Copyrights). enabled=true는 사용자가 아래 "
              "needs_review 항목을 확인·결정한 뒤에만 바꾼다. 문서별 API rightsinfo가 이 라이선스와 다르면 자동 승인하지 않는다."),
    "items": {
        "view": {"verdict": "confirmed",
                 "finding": "공개 웹사이트·공식 API로 누구나 열람 가능. 교수님 규정이 en.wikipedia.org/w/api.php 사용을 명시",
                 "evidence": f"rights_evidence/wikimedia_terms_of_use.json; {COURSE_PDF} p.2"},
        "store_index": {"verdict": "confirmed",
                        "finding": "CC BY-SA 4.0: 'Share — copy and redistribute the material in any medium or format "
                                   "for any purpose, even commercially.'",
                        "evidence": "rights_evidence/cc_by-sa_4.0_deed.html; cc_by-sa_4.0_legalcode.html "
                                    "('reproduce and Share the Licensed Material')"},
        "extract_chunk": {"verdict": "confirmed",
                          "finding": "CC BY-SA 4.0: 'Adapt — remix, transform, and build upon the material' "
                                     "(변경 표시 + ShareAlike 조건)",
                          "evidence": "rights_evidence/cc_by-sa_4.0_deed.html; wikipedia_reusing_content.json"},
        "ai_rag": {"verdict": "needs_review",
                   "finding": "deed·legalcode·Wikimedia 이용약관에서 AI·머신러닝 관련 조항 검색 결과 0건. 교수님 규정은 "
                              "Wikipedia(api.php)를 지식원으로 허용. 다만 '제한 조항을 찾지 못함'은 법적 판단이 아니므로 "
                              "사용자 확인 필요",
                   "evidence": f"rights_evidence/wikimedia_terms_of_use.json; cc_by-sa_4.0_legalcode.html; {COURSE_PDF}"},
        "redistribute_raw": {"verdict": "confirmed",
                             "finding": "무수정 원본(API 응답)을 재배포 가능. 조건: 문서 URL로 저자 표시 + 라이선스 링크",
                             "evidence": "rights_evidence/wikipedia_reusing_content.json (Attribution a); "
                                         "cc_by-sa_4.0_deed.html"},
        "share_modified": {"verdict": "confirmed",
                           "finding": "청크·인덱스 등 가공물을 공유할 때 CC BY-SA 4.0(이상)으로 공유하고 변경 사실을 표시",
                           "evidence": "rights_evidence/wikipedia_reusing_content.json (Copyleft/Share Alike, "
                                       "Indicate changes)"},
        "license_conditions": {"verdict": "confirmed",
                               "finding": "BY(저작자 표시)·SA(동일조건). 비상업(NC) 조건 없음",
                               "evidence": "rights_evidence/cc_by-sa_4.0_deed.html"},
        "embedded_media": {"verdict": "needs_review",
                           "finding": "이미지는 본문과 별개 라이선스(Wikipedia:Copyrights)지만 explaintext 텍스트만 받으므로 "
                                      "이미지는 해당 없음. 본문 안 인용문 등 다른 라이선스 텍스트가 섞였는지는 자동 확인 불가",
                           "evidence": "rights_evidence/wikipedia_copyrights_policy.json"},
    },
}


# ── 작은 도구 ────────────────────────────────────────────────────────
def now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%S%z")


def today() -> str:
    return time.strftime("%Y-%m-%d")


def sha256_file(p: Path) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def rel(p: Path) -> str:
    try:
        return Path(p).resolve().relative_to(ROOT).as_posix()
    except ValueError:
        raise SystemExit(f"{p}는 프로젝트 폴더 밖이다 (기록은 상대 경로로만 한다)")


def read_csv(p: Path) -> list[dict]:
    if not p.exists():
        return []
    with open(p, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def write_csv(p: Path, rows: list[dict], cols: list[str]) -> None:
    tmp = p.with_suffix(".tmp")
    with open(tmp, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow({c: r.get(c, "") for c in cols})
    tmp.replace(p)


def http_get(url: str, ua: str, tries: int = 6) -> bytes:
    """순차 요청. 429·5xx·연결 오류면 Retry-After(없으면 지수 대기)만큼 쉬고 다시 시도."""
    import urllib.error
    req = urllib.request.Request(url, headers={"User-Agent": ua})
    for attempt in range(tries):
        try:
            with urllib.request.urlopen(req, timeout=60) as r:
                return r.read()
        except urllib.error.HTTPError as e:
            if attempt == tries - 1 or e.code not in (429, 500, 502, 503, 504):
                raise
            ra = e.headers.get("Retry-After")
            time.sleep(float(ra) if ra and ra.isdigit() else 5 * 2 ** attempt)
        except (urllib.error.URLError, TimeoutError):
            if attempt == tries - 1:
                raise
            time.sleep(2 ** attempt)
    raise RuntimeError("unreachable")


def norm_tokens(text: str) -> list[str]:
    t = unicodedata.normalize("NFKC", str(text)).lower()
    return re.findall(r"[a-z0-9]+|[가-힣]+", t)


def shingles(tokens: list[str], n: int = 8) -> set[tuple]:
    return {tuple(tokens[i:i + n]) for i in range(len(tokens) - n + 1)}


SECRET_PATTERNS = [re.compile(p) for p in (r"up_[A-Za-z0-9]{20,}", r"sk-[A-Za-z0-9]{20,}",
                                           r"(?i)api[_-]?key\s*[:=]\s*['\"]?[A-Za-z0-9_\-]{12,}",
                                           r"(?i)authorization\s*:\s*bearer\s+[A-Za-z0-9_\-\.]{12,}")]
EMAIL_RE = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
TEMP_RE = re.compile(r"(^\.|^~\$|\.tmp$|\.bak$|\.swp$|^Thumbs\.db$|\.DS_Store$)")
MC_PATTERNS = [(re.compile(p, re.S), label) for p, label in (
    (r"\[ANSWER\]", "[ANSWER] 표기"),
    (r"(?i)answer\s*key", "answer key 문구"),
    (r"(?i)\bcorrect answer\s*(is|:)", "정답 표기 문구"),
    (r"(?i)\bMMLU", "MMLU 언급"),
    (r"QUESTION\s*\d+\)", "평가 문항 번호 형식 QUESTIONn)"),
    (r"\(A\)[^\n]{1,200}\n?\s*\(B\)[^\n]{1,200}\n?\s*\(C\)[^\n]{1,200}\n?\s*\(D\)", "객관식 선택지 묶음 (A)~(D)"),
)]


class CorpusManager:
    def __init__(self, base: str | Path = CORPUS, db: str | Path | None = None, embedder=None, actor: str = "user"):
        self.base = Path(base)
        self.raw = self.base / "raw_sources"
        self.evid = self.base / "rights_evidence"
        self.review = self.base / "review"
        self.upload = self.base / "upload"
        self.snaps = self.base / "index_snapshots"
        self.manifest_p = self.base / "source_manifest.csv"
        self.rights_p = self.base / "rights_audit.csv"
        self.log_p = self.base / "changelog.csv"
        self.versions_p = self.base / "source_versions.csv"
        self.config_p = self.base / "corpus_config.json"
        self.policy_p = self.base / "rights_policy.json"
        self.readme_p = self.base / "README.md"
        self.embedder = embedder
        self.actor = actor
        self.cfg = json.loads(self.config_p.read_text(encoding="utf-8")) if self.config_p.exists() else DEFAULT_CONFIG
        self.db = Path(db) if db else ROOT / self.cfg["db_path"]

    # ── 초기화 ────────────────────────────────────────────────────────
    def init(self) -> list[str]:
        made = []
        for d in (self.raw / "wikipedia", self.raw / "files", self.evid, self.review, self.snaps):
            d.mkdir(parents=True, exist_ok=True)
        if not self.config_p.exists():
            self.config_p.write_text(json.dumps(DEFAULT_CONFIG, ensure_ascii=False, indent=2), encoding="utf-8")
            self.cfg = DEFAULT_CONFIG
            made.append(rel(self.config_p))
        if not self.policy_p.exists():
            self.policy_p.write_text(json.dumps({"wikipedia_api": WIKI_POLICY}, ensure_ascii=False, indent=2),
                                     encoding="utf-8")
            made.append(rel(self.policy_p))
        if not self.manifest_p.exists():
            write_csv(self.manifest_p, self._course_rows(), MANIFEST_COLS)
            made.append(rel(self.manifest_p))
        if not self.rights_p.exists():
            write_csv(self.rights_p, [], RIGHTS_COLS)
            made.append(rel(self.rights_p))
        if not self.log_p.exists():
            write_csv(self.log_p, [], CHANGELOG_COLS)
            self.log("init", "", details="corpus 관리 폴더 생성 (수업 제공 자료 2행 기록)")
            made.append(rel(self.log_p))
        return made

    def _course_rows(self) -> list[dict]:
        """수업 제공 자료(관리 대상 아님, 기록용). 외부 자료가 아니라 업로드 대상도 아니다."""
        pdf = ROOT / "data" / "ewha.pdf"
        dp = ROOT / "data" / "docparse" / "ewha_document_parse.json"
        rows = []
        if pdf.exists():
            rows.append({"source_id": "course-ewha-pdf", "category": "course_provided", "file_name": "ewha.pdf",
                         "title": "이화여자대학교 학칙 (수업 제공 ewha.pdf)", "author_organization": "이화여자대학교 (수업 제공)",
                         "domain": "Ewha regulations", "document_type": "PDF", "version_revision": "unknown",
                         "original_url": "course_provided", "retrieval_date": "course_provided",
                         "retrieval_method": "수업 제공 파일", "raw_file_path": "data/ewha.pdf",
                         "file_hash": sha256_file(pdf), "selection_basis": "수업 제공 지식원",
                         "license_name": "course_provided", "license_version": "n/a", "license_url": "n/a",
                         "license_evidence": f"{COURSE_PDF} p.2 ('ewha.pdf may be used')",
                         "redistribution_permission": "n/a (수업 제공, 업로드 대상 아님)",
                         "rights_status": "course_provided", "ingestion_status": "not_managed",
                         "embedding_model": "solar-embedding-2 (passage: solar-embedding-2-passage)",
                         "chunker": "fixed 800/150",
                         "collection_name": "chroma_db ewha_fixed800 (numpy 원본 index/ewha_fixed800)",
                         "active": "true", "notes": "이 도구가 인덱싱하지 않음 (scripts/build_index.py → scripts/chroma_migrate.py)"})
        if dp.exists():
            rows.append({"source_id": "course-ewha-docparse", "category": "derived_from_course",
                         "file_name": dp.name, "title": "ewha.pdf의 Upstage Document Parse 결과",
                         "author_organization": "Upstage Document Parse로 변환 (원본: 수업 제공 ewha.pdf)",
                         "domain": "Ewha regulations", "document_type": "Document Parse JSON",
                         "version_revision": "unknown", "original_url": "derived (data/ewha.pdf)",
                         "retrieval_date": "unknown", "retrieval_method": "Upstage Document Parse API (규정상 허용)",
                         "raw_file_path": rel(dp), "file_hash": sha256_file(dp),
                         "selection_basis": "실험 S21 (표 보존 인덱스)", "license_name": "course_provided (파생)",
                         "license_version": "n/a", "license_url": "n/a", "license_evidence": f"{COURSE_PDF} p.2",
                         "redistribution_permission": "n/a (수업 제공 자료의 파생물)", "rights_status": "course_provided",
                         "ingestion_status": "not_managed", "collection_name": "numpy index/ewha_docparse",
                         "active": "false", "notes": "실험 S21에서만 사용. 추천 버전(C12)은 쓰지 않음"})
        return rows

    # ── 기록 ──────────────────────────────────────────────────────────
    def manifest(self) -> dict[str, dict]:
        return {r["source_id"]: r for r in read_csv(self.manifest_p)}

    def save_manifest(self, m: dict[str, dict]) -> None:
        write_csv(self.manifest_p, list(m.values()), MANIFEST_COLS)

    def log(self, action: str, source_id: str, version: str = "", file_hash: str = "", details: str = "",
            corpus_version: str = "") -> None:
        new = not self.log_p.exists()
        with open(self.log_p, "a", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=CHANGELOG_COLS)
            if new:
                w.writeheader()
            w.writerow({"timestamp": now(), "action": action, "source_id": source_id, "version": version,
                        "file_hash": file_hash, "actor": self.actor, "details": details,
                        "corpus_version": corpus_version})

    def record_version(self, sid: str, version: str, raw_path: str, file_hash: str, retrieval_date: str,
                       kind: str) -> None:
        """자료의 모든 판(원본 파일)을 덧붙여 기록 → 교체돼도 이전 판 원본을 추적할 수 있다."""
        rows = read_csv(self.versions_p)
        if any(r["source_id"] == sid and r["file_hash"] == file_hash for r in rows):
            return
        rows.append({"source_id": sid, "version": version, "raw_file_path": raw_path, "file_hash": file_hash,
                     "retrieval_date": retrieval_date, "recorded_at": now(), "kind": kind})
        write_csv(self.versions_p, rows, VERSION_COLS)

    def policy(self) -> dict:
        return json.loads(self.policy_p.read_text(encoding="utf-8")) if self.policy_p.exists() else {}

    def save_policy(self, p: dict) -> None:
        self.policy_p.write_text(json.dumps(p, ensure_ascii=False, indent=2), encoding="utf-8")

    def _set_rights_rows(self, sid: str, version: str, items: dict, decided_by: str) -> None:
        rows = [r for r in read_csv(self.rights_p) if not (r["source_id"] == sid and r["version"] == version)]
        labels = dict(RIGHT_ITEMS)
        for key, _ in RIGHT_ITEMS:
            it = items.get(key, {})
            rows.append({"source_id": sid, "version": version, "item": key, "item_label": labels[key],
                         "verdict": it.get("verdict", "needs_review"), "finding": it.get("finding", "unknown"),
                         "evidence": it.get("evidence", "unknown"), "decided_by": decided_by, "decided_at": now()})
        write_csv(self.rights_p, rows, RIGHTS_COLS)

    def rights_items(self, sid: str, version: str) -> dict:
        return {r["item"]: r for r in read_csv(self.rights_p) if r["source_id"] == sid and r["version"] == version}

    # ── 평가 문항 겹침 검사 ───────────────────────────────────────────
    def _eval_index(self):
        if getattr(self, "_eval_cache", None) is None:
            from .parser import load_questions
            qs = []
            for f in EVAL_FILES:
                p = ROOT / f
                if p.exists():
                    for q in load_questions(p):
                        stem = shingles(norm_tokens(q.stem))
                        gold = (q.meta.get("answers") or "").strip().strip("()")
                        ans = norm_tokens(q.options.get(gold, "")) if gold else []
                        qs.append({"file": f, "qid": q.qid, "stem": stem, "answer": ans,
                                   "preview": " ".join(q.stem.split())[:90]})
            self._eval_cache = qs
        return self._eval_cache

    def contamination(self, text: str) -> list[dict]:
        """평가 문항 지문(8단어 연속)과 겹치는지. 겹침 비율이 높으면 strong. 자동 검사의 한계: 바꿔 쓴 해설은 못 잡는다."""
        toks = norm_tokens(text)
        sh = shingles(toks)
        joined = " " + " ".join(toks) + " "
        hits = []
        for q in self._eval_index():
            if not q["stem"]:
                continue
            common = len(q["stem"] & sh)
            if not common:
                continue
            ratio = common / len(q["stem"])
            ans_in = len(q["answer"]) >= 3 and (" " + " ".join(q["answer"]) + " ") in joined
            hits.append({"file": q["file"], "qid": q["qid"], "overlap": round(ratio, 3), "answer_text_present": ans_in,
                         "strong": ratio >= 0.6 or (ratio >= 0.3 and ans_in), "preview": q["preview"]})
        return sorted(hits, key=lambda h: -h["overlap"])

    def patterns(self, text: str) -> list[str]:
        return [label for rx, label in MC_PATTERNS if rx.search(text)]

    def _screen(self, raw_path: Path) -> tuple[str, str]:
        """추가 시 학문적 진실성 검사 → (integrity_flag, 설명)."""
        from .doc_store import parse_file
        text = "\n".join(p.text for p in parse_file(raw_path).pages)
        hits = self.contamination(text)
        pats = self.patterns(text)
        strong = [h for h in hits if h["strong"]]
        if strong:
            return "eval_overlap_strong", "; ".join(f"{h['qid']}({h['overlap']})" for h in strong[:5])
        if hits or pats:
            return "needs_review", "; ".join([f"{h['qid']}({h['overlap']})" for h in hits[:5]] + pats)
        return "", ""

    # ── 위키백과 ──────────────────────────────────────────────────────
    def _wiki_get(self, params: dict) -> tuple[dict, str]:
        url = self.cfg["wikipedia_api"] + "?" + urllib.parse.urlencode(sorted(params.items()))
        return json.loads(http_get(url, wiki_user_agent(self.cfg)).decode("utf-8")), url

    def _wiki_fetch(self, title: str) -> tuple[dict, str, bytes]:
        """본문(전체 extract)·판·URL·사이트 라이선스 + 문서가 쓰는 틀(Template) 목록을 받아 원본 그대로 저장할 bytes로."""
        params = {"action": "query", "prop": "extracts|revisions|info", "explaintext": 1, "redirects": 1,
                  "titles": title, "rvprop": "ids|timestamp", "inprop": "url", "meta": "siteinfo",
                  "siprop": "rightsinfo", "format": "json", "formatversion": 2}
        resp, url = self._wiki_get(params)
        page = (resp.get("query") or {}).get("pages", [{}])[0]
        tresps = []
        if page.get("pageid"):
            tp = {"action": "query", "prop": "templates", "pageids": page["pageid"], "tlnamespace": 10,
                  "tllimit": "max", "format": "json", "formatversion": 2}
            for _ in range(20):                                     # 틀이 500개를 넘으면 continue로 이어 받음
                time.sleep(self.cfg.get("request_interval_s", 1.0))
                tr, turl = self._wiki_get(tp)
                tresps.append({"url": turl, "response": tr})
                if "continue" not in tr:
                    break
                tp = {**tp, **tr["continue"]}
        body = json.dumps({"url": url, "retrieved_at": now(), "response": resp, "templates_responses": tresps},
                          ensure_ascii=False, indent=1)
        return resp, url, body.encode("utf-8")

    def add_wiki(self, title: str, domain: str = "unknown", selection_basis: str = "user_request",
                 notes: str = "") -> tuple[str, str]:
        resp, url, body = self._wiki_fetch(title)
        page = (resp.get("query") or {}).get("pages", [{}])[0]
        if page.get("missing") or page.get("invalid") or not page.get("extract"):
            self.log("add_rejected", "", details=f"위키백과 '{title}': 문서 없음 또는 본문 비어 있음")
            return "", "rejected: 문서 없음/본문 비어 있음"
        pageid, revid = page["pageid"], page["revisions"][0]["revid"]
        sid, ver = f"wiki-{pageid}", str(revid)
        rights = (resp.get("query") or {}).get("rightsinfo") or {}
        m = self.manifest()
        old = m.get(sid)
        if old and old["version_revision"] == ver:
            self.log("recollect_same_revision", sid, ver, old["file_hash"],
                     f"'{page['title']}' 같은 판(revid {ver}) 재수집 → 원본·인덱스 변경 없음")
            return sid, "duplicate: 같은 판이 이미 있음 (변경 없음)"
        raw = self.raw / "wikipedia" / sid / f"rev{ver}.json"
        raw.parent.mkdir(parents=True, exist_ok=True)
        if not raw.exists():
            raw.write_bytes(body)
        h = sha256_file(raw)
        for r in m.values():
            if r["file_hash"] == h and r["source_id"] != sid:
                self.log("add_rejected", sid, ver, h, f"중복: {r['source_id']}와 원본이 같음")
                return "", f"rejected: {r['source_id']}와 같은 원본"
        flag, why = self._screen(raw)
        tpl_hits = third_party_templates(templates_in(json.loads(raw.read_text(encoding="utf-8"))))
        row = dict(old) if old else {}
        row.update({
            "source_id": sid, "category": "external", "file_name": raw.name, "title": page["title"],
            "author_organization": "Wikipedia contributors (저자 목록: 문서 역사 페이지)",
            "domain": domain if domain else (old or {}).get("domain", "unknown"),
            "document_type": "Wikipedia API JSON (prop=extracts, explaintext)",
            "version_revision": ver, "original_url": page.get("fullurl") or
            "https://en.wikipedia.org/wiki/" + urllib.parse.quote(page["title"].replace(" ", "_")),
            "retrieval_date": today(), "retrieval_method": f"MediaWiki API {self.cfg['wikipedia_api']}",
            "raw_file_path": rel(raw), "file_hash": h,
            "selection_basis": selection_basis or "unknown", "notes": notes or (old or {}).get("notes", ""),
            "integrity_flag": f"{flag}: {why}" if flag else "",
            "embedding_model": "", "chunker": "", "collection_name": "", "indexed_at": (old or {}).get("indexed_at", ""),
            "active": (old or {}).get("active", "false"), "chunk_count": (old or {}).get("chunk_count", "0"),
        })
        self.record_version(sid, ver, rel(raw), h, today(), "new_version" if old else "first")
        self._apply_wiki_policy(row, rights, tpl_hits)
        if flag == "eval_overlap_strong":
            row["rights_status"], row["ingestion_status"] = "on_hold", "on_hold"
            row["rights_basis"] = f"평가 문항과 크게 겹쳐 보류: {why}"
        elif flag and row["rights_status"] == "approved":
            row["rights_status"], row["ingestion_status"] = "pending_review", "pending_review"
            row["rights_basis"] += f"; 진실성 검사 표시({why})가 있어 사람 검토 전까지 인덱싱 안 함"
        m[sid] = row
        self.save_manifest(m)
        action = "new_version" if old else "add"
        detail = (f"'{page['title']}' revid {(old or {}).get('version_revision')}→{ver}" if old else
                  f"'{page['title']}' revid {ver}") + f", API rightsinfo: {rights.get('text', 'unknown')}"
        self.log(action, sid, ver, h, detail + (f" | 진실성 검사: {flag} {why}" if flag else ""))
        self.log("rights_auto" if row["rights_status"] == "approved" else "rights_pending", sid, ver, h,
                 row["rights_basis"])
        return sid, f"{action}: rights_status={row['rights_status']}" + (f", integrity={flag}" if flag else "")

    def _apply_wiki_policy(self, row: dict, rightsinfo: dict, tpl_hits: list[str] | None = None) -> None:
        pol = self.policy().get("wikipedia_api", WIKI_POLICY)
        for k in ("license_name", "license_version", "license_url", "license_evidence", "attribution_requirements",
                  "commercial_restrictions", "modification_restrictions", "redistribution_permission",
                  "ai_usage_restrictions"):
            row[k] = pol.get(k, "unknown")
        doc_url = str(rightsinfo.get("url", ""))
        matches = doc_url.startswith(pol.get("expected_license_url_prefix", "\0"))
        open_items = [k for k, it in pol.get("items", {}).items() if it.get("verdict") not in OK_VERDICTS]
        items = {k: dict(v) for k, v in pol.get("items", {}).items()}
        if not matches:
            row["license_name"], row["license_version"] = rightsinfo.get("text", "unknown"), "unknown"
            row["license_url"] = doc_url or "unknown"
            for it in items.values():
                it["verdict"] = "needs_review"
        if tpl_hits:                                            # 인용·외부 도입 텍스트가 있는 문서는 자동 승인 안 함
            items["embedded_media"] = {
                "verdict": "needs_review",
                "finding": "인용문·외부 도입 텍스트 틀 사용: " + ", ".join(tpl_hits[:8]) +
                           " → 제3자 저작물·인용문 권리를 자동으로 확인할 수 없어 검토 대상 (사용자 결정 2026-11-24)",
                "evidence": f"{row.get('raw_file_path', '')} (templates_responses)"}
            open_items = sorted(set(open_items) | {"embedded_media"})
        self._set_rights_rows(row["source_id"], row["version_revision"], items, "policy:wikipedia_api")
        row["rights_reviewed_at"] = now()
        if matches and pol.get("enabled") and not open_items:
            row["rights_status"], row["ingestion_status"] = "approved", "approved_pending_index"
            row["rights_basis"] = (f"위키백과 정책(rights_policy.json, {pol.get('signed_off_by') or '서명자 미기록'} "
                                   f"{pol.get('signed_off_at')}) + 문서 API rightsinfo 일치 ({doc_url})")
        else:
            why = []
            if not matches:
                why.append(f"문서 라이선스({rightsinfo.get('text', 'unknown')})가 정책과 다름")
            if not pol.get("enabled"):
                why.append("위키백과 정책이 아직 사용자 승인 전(enabled=false)")
            if open_items:
                why.append("추가 확인 필요 항목: " + ", ".join(open_items))
            if tpl_hits:
                why.append("인용·외부 도입 텍스트 틀: " + ", ".join(tpl_hits[:5]))
            row["rights_status"], row["ingestion_status"] = "pending_review", "pending_review"
            row["rights_basis"] = "; ".join(why)

    # ── 파일 (PDF·TXT·MD) ────────────────────────────────────────────
    def add_file(self, path: str | Path, source_id: str, title: str = "unknown", author: str = "unknown",
                 domain: str = "unknown", original_url: str = "unknown", retrieval_date: str = "unknown",
                 retrieval_method: str = "unknown", version: str = "", selection_basis: str = "user_request",
                 notes: str = "") -> tuple[str, str]:
        from .doc_store import SUPPORTED
        src = Path(path)
        if src.suffix.lower() not in SUPPORTED or src.suffix.lower() == ".json":
            raise SystemExit(f"add-file은 {', '.join(s for s in SUPPORTED if s != '.json')}만 (위키백과는 add-wiki)")
        if not re.fullmatch(r"[a-z0-9][a-z0-9._-]{2,60}", source_id) or source_id.startswith(("wiki-", "course-")):
            raise SystemExit("source_id는 소문자·숫자·._- 3~61자, wiki-·course-로 시작 불가")
        if retrieval_date not in UNKNOWN and not re.fullmatch(r"\d{4}-\d{2}-\d{2}", retrieval_date):
            raise SystemExit("수집 날짜는 YYYY-MM-DD")
        for f in EVAL_FILES:
            if (ROOT / f).exists() and sha256_file(ROOT / f) == sha256_file(src):
                raise SystemExit(f"평가 파일({f})과 같은 파일이라 Corpus에 넣을 수 없다")
        h = sha256_file(src)
        m = self.manifest()
        for r in m.values():
            if r["file_hash"] == h:
                if r["source_id"] == source_id:
                    self.log("recollect_same_version", source_id, r["version_revision"], h, "같은 파일 재등록 → 변경 없음")
                    return source_id, "duplicate: 같은 파일이 이미 있음 (변경 없음)"
                self.log("add_rejected", source_id, "", h, f"중복: {r['source_id']}와 같은 파일")
                return "", f"rejected: {r['source_id']}와 같은 파일"
        raw = self.raw / "files" / source_id / f"{h[:12]}_{re.sub(r'[^A-Za-z0-9._-]', '_', src.name)}"
        raw.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, raw)
        old = m.get(source_id)
        flag, why = self._screen(raw)
        row = {c: "unknown" for c in MANIFEST_COLS}
        if old:
            row.update(old)
        row.update({
            "source_id": source_id, "category": "external", "file_name": raw.name, "title": title,
            "author_organization": author, "domain": domain, "document_type": src.suffix[1:].upper(),
            "version_revision": version or h[:12], "original_url": original_url, "retrieval_date": retrieval_date,
            "retrieval_method": retrieval_method, "raw_file_path": rel(raw), "file_hash": h,
            "selection_basis": selection_basis or "unknown", "notes": notes,
            "rights_status": "on_hold" if flag == "eval_overlap_strong" else "pending_review",
            "ingestion_status": "on_hold" if flag == "eval_overlap_strong" else "pending_review",
            "rights_basis": "새 자료(또는 새 판)는 권리 검토 전이라 인덱싱하지 않음", "rights_reviewed_at": "",
            "integrity_flag": f"{flag}: {why}" if flag else "",
            "chunk_count": (old or {}).get("chunk_count", "0"), "active": (old or {}).get("active", "false"),
            "embedding_model": "", "chunker": "", "collection_name": "", "indexed_at": (old or {}).get("indexed_at", ""),
            "corpus_version": (old or {}).get("corpus_version", ""),
        })
        for k in ("license_name", "license_version", "license_url", "license_evidence", "attribution_requirements",
                  "commercial_restrictions", "modification_restrictions", "redistribution_permission",
                  "ai_usage_restrictions"):
            row[k] = "pending_review"
        m[source_id] = row
        self.save_manifest(m)
        self.record_version(source_id, row["version_revision"], rel(raw), h, retrieval_date,
                            "new_version" if old else "first")
        self._set_rights_rows(source_id, row["version_revision"], {}, "system (검토 전)")
        action = "new_version" if old else "add"
        self.log(action, source_id, row["version_revision"], h,
                 (f"판 교체 {old['version_revision']}→{row['version_revision']} (권리 재검토 필요)" if old else
                  f"'{title}' 등록") + (f" | 진실성 검사: {flag} {why}" if flag else ""))
        return source_id, f"{action}: rights_status={row['rights_status']}" + (f", integrity={flag}" if flag else "")

    # ── 권리 결정 ─────────────────────────────────────────────────────
    def rights_template(self, sid: str) -> Path:
        m = self.manifest()
        if sid not in m:
            raise SystemExit(f"없는 source_id: {sid}")
        r = m[sid]
        cur = self.rights_items(sid, r["version_revision"])
        tpl = {"source_id": sid, "version": r["version_revision"], "title": r["title"],
               "_안내": ("각 항목 verdict는 confirmed / not_applicable / needs_review / not_allowed. evidence에는 공식 "
                        "라이선스·약관 URL이나 rights_evidence/ 파일을 적는다. rights_status를 approved로 하려면 8개 항목이 "
                        "모두 confirmed·not_applicable이고 redistribute_raw가 confirmed여야 한다."),
               **{k: r.get(k, "unknown") for k in ("license_name", "license_version", "license_url",
                                                    "license_evidence", "attribution_requirements",
                                                    "commercial_restrictions", "modification_restrictions",
                                                    "redistribution_permission", "ai_usage_restrictions")},
               "rights_status": r["rights_status"], "integrity_reviewed": False, "integrity_review_note": "",
               "items": {k: {"label": lab, "verdict": cur.get(k, {}).get("verdict", "needs_review"),
                             "finding": cur.get(k, {}).get("finding", "unknown"),
                             "evidence": cur.get(k, {}).get("evidence", "unknown")} for k, lab in RIGHT_ITEMS}}
        self.review.mkdir(parents=True, exist_ok=True)
        p = self.review / f"{sid}_rights.json"
        p.write_text(json.dumps(tpl, ensure_ascii=False, indent=2), encoding="utf-8")
        return p

    def apply_rights(self, sid: str, data: dict, decided_by: str = "user") -> str:
        m = self.manifest()
        if sid not in m:
            raise SystemExit(f"없는 source_id: {sid}")
        r = m[sid]
        if data.get("version") and data["version"] != r["version_revision"]:
            raise SystemExit(f"검토 파일의 판({data['version']})이 현재 판({r['version_revision']})과 다르다")
        status = data.get("rights_status", "pending_review")
        if status == "approved" and sid in self.hold_locks():
            raise SystemExit(f"{sid}: hold_locks.json에 잠긴 자료 — 사용자 승인 전 approved로 바꿀 수 없음")
        if status not in ("approved", "pending_review", "on_hold"):
            raise SystemExit("rights_status는 approved / pending_review / on_hold")
        items = {k: v for k, v in (data.get("items") or {}).items() if k in dict(RIGHT_ITEMS)}
        problems = []
        if status == "approved":
            for k in ("license_name", "license_version", "license_url", "license_evidence"):
                if str(data.get(k, "")).strip().lower() in UNKNOWN:
                    problems.append(f"{k} 미확인")
            if data.get("redistribution_permission") not in ("yes", "yes_with_conditions"):
                problems.append("원본 재공유 불가 또는 미확인 (교수님 규정상 사용 외부 원본은 공유해야 함)")
            for k, lab in RIGHT_ITEMS:
                v = items.get(k, {}).get("verdict", "needs_review")
                if v not in OK_VERDICTS:
                    problems.append(f"{lab}: {VERDICTS.get(v, v)}")
                if v in OK_VERDICTS and str(items.get(k, {}).get("evidence", "")).strip().lower() in UNKNOWN:
                    problems.append(f"{lab}: 근거 없음")
            if items.get("redistribute_raw", {}).get("verdict") != "confirmed":
                problems.append("원본 재공유 항목이 confirmed가 아님")
            for k in ("original_url", "retrieval_date"):
                if str(r.get(k, "")).strip().lower() in UNKNOWN:
                    problems.append(f"{k} 없음 (교수님 규정: 원 출처 URL·수집 날짜 필수)")
            if r.get("integrity_flag") and not data.get("integrity_reviewed"):
                problems.append(f"진실성 검사 표시({r['integrity_flag'][:60]})를 사람이 검토했다는 기록 없음 "
                                "(integrity_reviewed=true, integrity_review_note)")
        if problems:
            self.log("rights_rejected", sid, r["version_revision"], r["file_hash"], " | ".join(problems))
            raise SystemExit("approved로 바꿀 수 없다:\n  - " + "\n  - ".join(problems))
        for k in ("license_name", "license_version", "license_url", "license_evidence", "attribution_requirements",
                  "commercial_restrictions", "modification_restrictions", "redistribution_permission",
                  "ai_usage_restrictions"):
            if k in data:
                r[k] = data[k]
        r["rights_status"] = status
        r["rights_basis"] = f"검토 파일 적용 ({decided_by})" + (f"; 진실성 검토: {data.get('integrity_review_note')}"
                                                               if data.get("integrity_reviewed") else "")
        r["rights_reviewed_at"] = now()
        if r["ingestion_status"] != "removed":
            r["ingestion_status"] = {"approved": "approved_pending_index", "on_hold": "on_hold"}.get(status,
                                                                                                    "pending_review")
        self._set_rights_rows(sid, r["version_revision"], items, decided_by)
        self.save_manifest(m)
        self.log("rights_update", sid, r["version_revision"], r["file_hash"], f"rights_status={status} ({decided_by})")
        return status

    def recheck_wiki(self) -> list[str]:
        """위키백과 정책이 바뀐 뒤, 보관된 원본의 rightsinfo로 위키 자료의 권리를 다시 판정 (API 호출 없음)."""
        m, changed = self.manifest(), []
        for sid, r in m.items():
            if not sid.startswith("wiki-") or r["ingestion_status"] == "removed" or r["rights_status"] == "on_hold":
                continue
            body = json.loads((ROOT / r["raw_file_path"]).read_text(encoding="utf-8"))
            resp = body["response"]
            before = r["rights_status"]
            self._apply_wiki_policy(r, (resp.get("query") or {}).get("rightsinfo") or {},
                                    third_party_templates(templates_in(body)))
            if r.get("integrity_flag") and r["rights_status"] == "approved":
                r["rights_status"], r["ingestion_status"] = "pending_review", "pending_review"
                r["rights_basis"] += "; 진실성 검사 표시가 있어 사람 검토 필요"
            if r["rights_status"] != before:
                changed.append(sid)
                self.log("rights_recheck", sid, r["version_revision"], r["file_hash"], f"{before}→{r['rights_status']}")
        self.save_manifest(m)
        return changed

    def policy_set(self, item: str, verdict: str, finding: str, evidence: str) -> None:
        p = self.policy()
        if item not in dict(RIGHT_ITEMS) or verdict not in VERDICTS:
            raise SystemExit(f"item은 {list(dict(RIGHT_ITEMS))}, verdict는 {list(VERDICTS)}")
        p["wikipedia_api"]["items"][item] = {"verdict": verdict, "finding": finding, "evidence": evidence}
        self.save_policy(p)
        self.log("policy_update", "policy:wikipedia_api", details=f"{item}={verdict}: {finding}")

    def policy_enable(self, by: str, enable: bool = True) -> None:
        p = self.policy()
        w = p["wikipedia_api"]
        if enable:
            open_items = [k for k, it in w["items"].items() if it.get("verdict") not in OK_VERDICTS]
            if open_items:
                raise SystemExit("확인되지 않은 항목이 있어 켤 수 없다: " + ", ".join(open_items))
            if not by:
                raise SystemExit("--by 로 확인한 사람을 적어야 한다")
        w["enabled"], w["signed_off_by"], w["signed_off_at"] = enable, by if enable else "", now() if enable else ""
        self.save_policy(p)
        self.log("policy_enable" if enable else "policy_disable", "policy:wikipedia_api", details=f"by {by}")

    # ── 보류·삭제·복원 ───────────────────────────────────────────────
    def hold_locks(self) -> dict:
        """사용자 승인 전까지 다시 활성화하면 안 되는 자료 (corpus/hold_locks.json). 풀려면 사용자 승인 후 그 항목을 직접 지운다."""
        p = self.base / "hold_locks.json"
        return json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}

    def set_state(self, sid: str, state: str, reason: str) -> None:
        if state == "restore" and sid in self.hold_locks():
            raise SystemExit(f"{sid}: hold_locks.json에 잠긴 자료 — 사용자 승인 전 재활성화 금지 ({self.hold_locks()[sid]['reason'][:80]})")
        m = self.manifest()
        if sid not in m or m[sid]["category"] != "external":
            raise SystemExit(f"관리 대상 외부 자료가 아니다: {sid}")
        r = m[sid]
        if state == "removed":
            r["ingestion_status"] = "removed"
        elif state == "on_hold":
            r["rights_status"], r["ingestion_status"] = "on_hold", "on_hold"
        elif state == "restore":
            if r["ingestion_status"] != "removed":
                raise SystemExit("removed 상태가 아니다")
            r["ingestion_status"] = "approved_pending_index" if r["rights_status"] == "approved" else r["rights_status"]
        self.save_manifest(m)
        self.log({"removed": "remove", "on_hold": "hold", "restore": "restore"}[state], sid, r["version_revision"],
                 r["file_hash"], reason + " (원본 파일은 raw_sources/에 그대로 보관)")

    # ── 동기화 ────────────────────────────────────────────────────────
    def _store(self, db: Path | None = None):
        from .doc_store import DocStore
        ch = self.cfg["chunker"]
        return DocStore(db=db or self.db, collection=self.cfg["collection"], embedder=self.embedder,
                        size=ch["size"], overlap=ch["overlap"],
                        embedder_id=(self.embedder.model_id if self.embedder is not None
                                     else self.cfg["embedding"]["model_id"]))

    def _desired(self, m: dict) -> dict:
        out = {}
        locks = self.hold_locks()
        for sid, r in m.items():
            if sid in locks:                                     # 잠긴 자료는 상태와 상관없이 검색 DB에 넣지 않는다
                continue
            if r["category"] == "external" and r["rights_status"] == "approved" and r["ingestion_status"] not in (
                    "removed", "on_hold"):
                extra = {"source_id": sid, "version": r["version_revision"], "title": r["title"],
                         "domain": r["domain"], "source_url": r["original_url"], "collected_at": r["retrieval_date"],
                         "license": f"{r['license_name']} {r['license_version']}", "license_url": r["license_url"],
                         "raw_sha256": r["file_hash"]}
                from .corpus_processing import processed_path
                pp = processed_path(self.base, r)                # 인용 제외 가공본이 있으면 그것을 인덱싱
                if pp is not None:
                    extra.update(source_type="wikipedia" if sid.startswith("wiki-") else r["document_type"],
                                 processed_file=rel(pp))
                out[sid] = (pp or ROOT / r["raw_file_path"], extra)
        return out

    def corpus_version(self, m: dict | None = None) -> str:
        m = m or self.manifest()
        act = sorted((sid, m[sid]["version_revision"], m[sid]["file_hash"], sha256_file(path))   # 가공본 해시까지
                     for sid, (path, _) in self._desired(m).items())
        if not act:
            return "ext-empty"
        payload = {"sources": act, "chunker": self.cfg["chunker"], "embedding": self.cfg["embedding"]["model_id"],
                   "collection": self.cfg["collection"]}
        if str(self.cfg["embedding"].get("normalize", "")).startswith("none"):
            payload["vectors"] = "raw (no self-normalization)"   # 2026-11-26~: 같은 자료라도 벡터가 다르면 다른 버전
        h = hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()
        return "ext-" + h[:10]

    def plan_embedding(self) -> dict:
        """API를 부르지 않고 이번 sync에서 새로 임베딩할 청크 수를 센다."""
        from .corpus import chunk_fixed
        from .doc_store import parse_file
        m = self.manifest()
        desired = self._desired(m)
        st = self._store()
        st.cache = self.snapshot_cache()
        have = {}
        got = get_all(st.col, ["documents", "metadatas"])
        for doc, md in zip(got["documents"], got["metadatas"]):
            have.setdefault(md["doc_id"], (md["doc_sha256"], set()))[1].add(doc)
        n, chars = 0, 0
        for sid, (path, _) in desired.items():
            sha = sha256_file(path)
            if sid in have and have[sid][0] == sha:
                continue
            ch = self.cfg["chunker"]
            texts = {c.text for c in chunk_fixed(parse_file(path).pages, ch["size"], ch["overlap"])}
            new = [t for t in texts if t not in st.cache and t not in (have.get(sid, ("", set()))[1])]
            n += len(new)
            chars += sum(len(t) for t in new)
        return {"to_embed_chunks": n, "to_embed_chars": chars, "est_tokens": chars // 4,
                "est_cost_usd": round(chars / 4 / 1e6 * 0.02, 5)}

    def sync(self, allow_embedding: bool = True) -> dict:
        """allow_embedding=False면 새 임베딩이 필요 없는 변경(삭제·보류·metadata)만 반영한다."""
        m = self.manifest()
        st = self._store()
        st.cache = self.snapshot_cache()
        desired = self._desired(m)
        if self.embedder is None and allow_embedding:
            st._emb = metered_embedder()
        if not allow_embedding:
            indexed = st.docs_in_db()
            desired = {s: v for s, v in desired.items() if s in indexed and indexed[s]["sha"] == sha256_file(v[0])}
        res = st.apply(desired)
        counts = {d: v["chunks"] for d, v in st.docs_in_db().items()}
        ver = self.corpus_version(m)
        t = now()
        ch = self.cfg["chunker"]
        for sid, r in m.items():
            if r["category"] != "external":
                continue
            if sid in counts:
                if sid in res["added"] or sid in res["changed"] or not r.get("indexed_at"):
                    r["indexed_at"] = t
                r.update({"ingestion_status": "indexed", "active": "true", "chunk_count": str(counts[sid]),
                          "embedding_model": st.embedder_id, "chunker": f"{ch['type']} {ch['size']}/{ch['overlap']}",
                          "collection_name": self.cfg["collection"], "corpus_version": ver})
            else:
                r.update({"active": "false", "chunk_count": "0"})
                if r["ingestion_status"] == "indexed":
                    r["ingestion_status"] = "pending_review"
        self.save_manifest(m)
        for key, action in (("added", "index"), ("changed", "reindex"), ("removed", "unindex"),
                            ("meta_updated", "meta_update")):
            for sid in res[key]:
                r = m.get(sid, {})
                self.log(action, sid, r.get("version_revision", ""), r.get("file_hash", ""),
                         f"청크 {counts.get(sid, 0)}개", ver)
        snap = self.export_snapshot(ver, st)
        used = getattr(st._emb, "tokens", None) if st._emb is not None else None
        if used:
            cost = round(used / 1e6 * 0.02, 6)
            st.stats.update(tokens=used, cost_usd=cost)
            up = self.base / "embedding_usage.csv"
            rows = read_csv(up) + [{"time": now(), "corpus_version": ver, "chunks_embedded": st.stats["embedded_chunks"],
                                    "tokens": used, "requests": st._emb.requests, "usd_at_0.02_per_1M": cost,
                                    "model": self.cfg["embedding"]["passage_model"]}]
            write_csv(up, rows, ["time", "corpus_version", "chunks_embedded", "tokens", "requests",
                                 "usd_at_0.02_per_1M", "model"])
        self.write_generated(m)
        if any(res[k] for k in ("added", "changed", "removed", "meta_updated")):
            self.log("sync", "", details=f"Corpus {ver}: 새 임베딩 {st.stats['embedded_chunks']}청크, "
                                         f"재사용 {st.stats['reused_chunks']}청크, 스냅샷 {snap}", corpus_version=ver)
        return {**res, "corpus_version": ver, "stats": st.stats, "snapshot": snap}

    # ── 스냅샷 (API 없이 복원) ───────────────────────────────────────
    def export_snapshot(self, ver: str, st=None) -> str:
        if ver == "ext-empty":
            return "(외부 자료 0개 — 스냅샷 없음)"
        st = st or self._store()
        d = self.snaps / ver
        got = get_all(st.col, ["documents", "metadatas", "embeddings"])
        if (d / "meta.json").exists():
            old_ids = [json.loads(x)["id"] for x in (d / "chunks.jsonl").read_text(encoding="utf-8").splitlines() if x.strip()]
            old_txt = hashlib.sha256((d / "chunks.jsonl").read_bytes()).hexdigest()
            if sorted(old_ids) == sorted(got["ids"]):
                return rel(d)
            self.log("snapshot_replace", "", details=f"{ver} 스냅샷이 DB와 달라 다시 저장 (이전 chunks.jsonl {old_txt[:12]})")
        order = sorted(range(len(got["ids"])), key=lambda i: got["ids"][i])
        d.mkdir(parents=True, exist_ok=True)
        with open(d / "chunks.jsonl", "w", encoding="utf-8") as f:
            for i in order:
                f.write(json.dumps({"id": got["ids"][i], "text": got["documents"][i], "metadata": got["metadatas"][i]},
                                   ensure_ascii=False) + "\n")
        emb = got.get("embeddings")
        vecs = np.asarray([emb[i] for i in order], dtype=np.float32) if len(order) else np.zeros((0, 0), np.float32)
        np.save(d / "vectors.npy", vecs)
        (d / "meta.json").write_text(json.dumps({
            "corpus_version": ver, "created_at": now(), "n_chunks": len(order), "config": self.cfg,
            "sources": sorted({got["metadatas"][i]["source_id"] for i in order}),
            "chromadb": _ver("chromadb"), "note": "Chroma에 저장된 벡터를 그대로 꺼낸 것 (cosine 컬렉션은 길이 1로 정규화됨)",
        }, ensure_ascii=False, indent=2), encoding="utf-8")
        return rel(d)

    def snapshot_cache(self) -> dict:
        cache = {}
        snaps = [d for d in (self.snaps.glob("ext-*") if self.snaps.exists() else []) if (d / "meta.json").exists()]
        # 오래된 스냅샷부터 읽어 같은 본문이면 최신 스냅샷 벡터가 남게 한다 (2026-11-26 원본 벡터 재임베딩 이후 정규화 벡터 재사용 방지)
        for d in sorted(snaps, key=lambda d: json.loads((d / "meta.json").read_text(encoding="utf-8")).get("created_at", "")):
            if not (d / "vectors.npy").exists():
                continue
            vecs = np.load(d / "vectors.npy")
            with open(d / "chunks.jsonl", encoding="utf-8") as f:
                for line, v in zip(f, vecs):
                    cache[json.loads(line)["text"]] = v
        return cache

    def restore(self, ver: str, db: Path) -> int:
        from .chroma_store import SPACE, client
        d = self.snaps / ver
        meta = json.loads((d / "meta.json").read_text(encoding="utf-8"))
        rows = [json.loads(x) for x in (d / "chunks.jsonl").read_text(encoding="utf-8").splitlines() if x.strip()]
        vecs = np.load(d / "vectors.npy")
        c = client(db)
        if self.cfg["collection"] in [x.name for x in c.list_collections()]:
            raise SystemExit(f"{db}에 이미 {self.cfg['collection']} 컬렉션이 있다 (빈 폴더에 복원)")
        ch = meta["config"]["chunker"]
        col = c.create_collection(self.cfg["collection"], configuration={"hnsw": {"space": SPACE}},
                                  embedding_function=None,
                                  metadata={"kind": "external_docs", "chunker": f"fixed {ch['size']}/{ch['overlap']}",
                                            "embedder": meta["config"]["embedding"]["model_id"]})
        step = c.get_max_batch_size()
        for s in range(0, len(rows), step):
            col.add(ids=[r["id"] for r in rows[s:s + step]], documents=[r["text"] for r in rows[s:s + step]],
                    metadatas=[r["metadata"] for r in rows[s:s + step]], embeddings=vecs[s:s + step])
        return col.count()

    # ── 생성 문서 ─────────────────────────────────────────────────────
    def write_generated(self, m: dict | None = None) -> None:
        from .corpus_processing import change_summary
        m = m or self.manifest()
        act = [r for r in m.values() if r["category"] == "external" and r["active"] == "true"]
        lines = ["# 저작자 표시 (ATTRIBUTION)", "",
                 "이 Corpus에 들어 있는(활성) 외부 자료와 라이선스. scripts/corpus.py가 자동으로 만든다.", ""]
        for r in sorted(act, key=lambda x: x["source_id"]):
            if r["source_id"].startswith("wiki-"):
                t = urllib.parse.quote(r["title"].replace(" ", "_"))
                lines.append(f"- **{r['title']}** — Wikipedia, {r['original_url']} (revision {r['version_revision']}, "
                             f"수집 {r['retrieval_date']}). 저자: Wikipedia contributors, 목록은 "
                             f"https://en.wikipedia.org/w/index.php?title={t}&action=history . "
                             f"라이선스: {r['license_name']} {r['license_version']} ({r['license_url']}). "
                             "변경: MediaWiki API로 일반 텍스트(extracts, explaintext)를 받음; "
                             f"{change_summary(self.base, r)} 가공물은 같은 라이선스로 공유.")
            else:
                lines.append(f"- **{r['title']}** — {r['author_organization']}, {r['original_url']} "
                             f"(판 {r['version_revision']}, 수집 {r['retrieval_date']}). 라이선스: {r['license_name']} "
                             f"{r['license_version']} ({r['license_url']}). 표시 조건: {r['attribution_requirements']}. "
                             f"변경: {change_summary(self.base, r)}")
        if not act:
            lines.append("(활성 외부 자료 없음)")
        (self.base / "ATTRIBUTION.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
        n_wiki = sum(1 for r in act if r["source_id"].startswith("wiki-"))
        (self.base / "LICENSE_NOTICE.md").write_text(LICENSE_NOTICE.format(
            code_license=("저장소 루트의 LICENSE 파일을 따름" if (ROOT / "LICENSE").exists() else
                          "미지정 — 저장소에 LICENSE 파일이 없음. 팀이 정할 사항이며, 이 고지는 코드에 적용되지 않음"),
            n_wiki=n_wiki, chunker=f"{self.cfg['chunker']['size']}자 청크({self.cfg['chunker']['overlap']}자 겹침)",
            model=self.cfg["embedding"]["model_id"], collection=self.cfg["collection"]), encoding="utf-8")
        queue = []
        for r in m.values():
            if r["category"] != "external" or r["ingestion_status"] in ("indexed", "removed"):
                continue
            items = self.rights_items(r["source_id"], r["version_revision"])
            open_items = [f"{it['item_label']}({VERDICTS.get(it['verdict'], it['verdict'])})" for it in items.values()
                          if it["verdict"] not in OK_VERDICTS]
            queue.append({"source_id": r["source_id"], "title": r["title"], "version": r["version_revision"],
                          "rights_status": r["rights_status"], "ingestion_status": r["ingestion_status"],
                          "open_items": "; ".join(open_items), "integrity_flag": r.get("integrity_flag", ""),
                          "reason": r.get("rights_basis", ""),
                          "next_step": f"python scripts/corpus.py rights-template {r['source_id']} → 검토 → "
                                       f"rights {r['source_id']} --from <파일>"})
        self.review.mkdir(parents=True, exist_ok=True)
        write_csv(self.review / "review_queue.csv", queue, ["source_id", "title", "version", "rights_status",
                                                             "ingestion_status", "open_items", "integrity_flag",
                                                             "reason", "next_step"])
        if self.readme_p.exists():
            txt = self.readme_p.read_text(encoding="utf-8")
            if SRC_BEGIN in txt and SRC_END in txt:
                table = ["| source_id | 제목 | 원 출처 URL | 수집 날짜 | 판 | 라이선스 | 상태 |", "|---|---|---|---|---|---|---|"]
                for r in sorted(m.values(), key=lambda x: (x["category"], x["source_id"])):
                    table.append(f"| {r['source_id']} | {r['title']} | {r['original_url']} | {r['retrieval_date']} | "
                                 f"{r['version_revision']} | {r['license_name']} {r['license_version']} | "
                                 f"{r['rights_status']} / {r['ingestion_status']} / active={r['active']} |")
                a, b = txt.split(SRC_BEGIN)[0], txt.split(SRC_END)[1]
                self.readme_p.write_text(a + SRC_BEGIN + "\n" + "\n".join(table) + "\n" + SRC_END + b,
                                         encoding="utf-8")

    def write_environment(self) -> dict:
        env = {"recorded_at": now(), "python": sys.version.split()[0], "platform": platform.platform(),
               "packages": {p: _ver(p) for p in ("chromadb", "numpy", "openai", "pymupdf", "pandas", "python-dotenv",
                                                 "httpx")}}
        (self.base / "environment.json").write_text(json.dumps(env, ensure_ascii=False, indent=2), encoding="utf-8")
        (self.base / "requirements-corpus.txt").write_text(
            "# corpus 관리·Chroma에 필요한 패키지 (이 노트북에서 검증한 정확한 버전)\n" +
            "".join(f"{p}=={v}\n" for p, v in env["packages"].items() if v != "not installed"), encoding="utf-8")
        return env

    # ── 클라우드 업로드 준비 ─────────────────────────────────────────
    def prepare_upload(self) -> list[tuple[str, str, str]]:
        m = self.manifest()
        self.write_generated(m)                                 # ATTRIBUTION·LICENSE_NOTICE를 최신으로
        marker = self.base / ".upload_generated"                # 업로드 폴더 밖에 둔다 (올라가지 않게)
        if self.upload.exists():
            if not marker.exists():
                raise SystemExit(f"{rel(self.upload)}에 이 도구가 만들지 않은 내용이 있어 지우지 않는다. 직접 확인할 것")
            shutil.rmtree(self.upload)
        self.upload.mkdir(parents=True)
        marker.write_text(f"corpus/upload/는 scripts/corpus.py prepare-upload가 만든 폴더 (다시 만들 때 통째로 지움). {now()}\n",
                          encoding="utf-8")
        act = [r for r in m.values() if r["category"] == "external" and r["active"] == "true"]
        rows, results = [], []
        for r in sorted(act, key=lambda x: x["source_id"]):
            src = ROOT / r["raw_file_path"]
            dst = self.upload / r["source_id"] / Path(r["raw_file_path"]).name
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dst)
            rows.append({"source_id": r["source_id"], "title": r["title"], "file": rel(dst).split("/upload/", 1)[-1],
                         "sha256": sha256_file(dst), "original_url": r["original_url"],
                         "retrieval_date": r["retrieval_date"], "version": r["version_revision"],
                         "license": f"{r['license_name']} {r['license_version']}", "license_url": r["license_url"]})
        write_csv(self.upload / "UPLOAD_MANIFEST.csv", rows, ["source_id", "title", "file", "sha256", "original_url",
                                                               "retrieval_date", "version", "license", "license_url"])
        shutil.copy2(self.base / "ATTRIBUTION.md", self.upload / "ATTRIBUTION.md")
        shutil.copy2(self.base / "LICENSE_NOTICE.md", self.upload / "LICENSE_NOTICE.md")
        excluded = [{"source_id": r["source_id"], "title": r["title"], "rights_status": r["rights_status"],
                     "ingestion_status": r["ingestion_status"], "reason": r.get("rights_basis", "")}
                    for r in m.values() if r["category"] == "external" and r["active"] != "true"]
        self.review.mkdir(parents=True, exist_ok=True)
        write_csv(self.review / "excluded_from_upload.csv", excluded,
                  ["source_id", "title", "rights_status", "ingestion_status", "reason"])
        # 검사
        files = [p for p in self.upload.rglob("*") if p.is_file()]
        want = {r["source_id"] for r in act}
        have = {p.relative_to(self.upload).parts[0] for p in files if len(p.relative_to(self.upload).parts) > 1}
        results.append(("모든 활성 원본 포함", "PASS" if want == have else "FAIL",
                        f"활성 {len(want)}개 / 폴더 {len(have)}개" + (f", 빠짐 {sorted(want - have)}" if want - have else "")))
        bad_rights = [r["source_id"] for r in act if r["rights_status"] != "approved"
                      or r["redistribution_permission"] not in ("yes", "yes_with_conditions")]
        results.append(("공유 불가·권리 미확인 자료 없음", "PASS" if not bad_rights else "FAIL",
                        ", ".join(bad_rights) or f"활성 {len(act)}개 모두 approved·재공유 가능"))
        temp = [p.name for p in files if TEMP_RE.search(p.name)]
        hashes = {}
        for p in files:
            hashes.setdefault(sha256_file(p), []).append(p.name)
        dup = [v for v in hashes.values() if len(v) > 1 and not all(n.endswith(".md") or n.endswith(".csv") for n in v)]
        results.append(("임시·중복 파일 없음", "PASS" if not temp and not dup else "FAIL",
                        f"임시 {temp or 0}, 중복 {dup or 0}"))
        key = _env_key()
        secret_hits, email_hits = [], 0
        for p in files:
            t = p.read_bytes().decode("utf-8", errors="ignore")
            if any(rx.search(t) for rx in SECRET_PATTERNS) or (key and key in t):
                secret_hits.append(p.name)
            email_hits += len(EMAIL_RE.findall(t))
        results.append(("API 키·인증정보 없음", "PASS" if not secret_hits else "FAIL", ", ".join(secret_hits) or
                        "키 형식(up_·sk-·api_key=·Bearer)과 .env의 실제 키 값 모두 없음"))
        results.append(("개인정보(이메일 형식) 없음", "PASS" if not email_hits else "NEEDS REVIEW",
                        f"이메일 형식 {email_hits}건" + (" — 원문에 원래 있던 공개 주소인지 사람이 확인" if email_hits else "")))
        broken = []
        for r in act:
            dst = self.upload / r["source_id"] / Path(r["raw_file_path"]).name
            if sha256_file(dst) != r["file_hash"]:
                broken.append(f"{r['source_id']}(해시 불일치)")
            elif dst.suffix == ".json":
                try:
                    json.loads(dst.read_text(encoding="utf-8"))
                except ValueError:
                    broken.append(f"{r['source_id']}(JSON 손상)")
            elif dst.suffix == ".pdf":
                try:
                    import pymupdf
                    pymupdf.open(str(dst)).close()
                except Exception:
                    broken.append(f"{r['source_id']}(PDF 손상)")
        results.append(("원본 손상 없음·Manifest와 일치", "PASS" if not broken else "FAIL",
                        ", ".join(broken) or "해시·형식 모두 일치"))
        miss = [r["source_id"] for r in act if str(r["original_url"]).lower() in UNKNOWN
                or str(r["retrieval_date"]).lower() in UNKNOWN]
        results.append(("출처·수집 날짜 추적 가능", "PASS" if not miss else "FAIL", ", ".join(miss) or
                        "UPLOAD_MANIFEST.csv에 URL·수집일·판·라이선스 기록"))
        results.append(("권한 불명확 자료는 검토 목록으로 분리", "PASS",
                        f"{len(excluded)}개 → {rel(self.review / 'excluded_from_upload.csv')}"))
        results.append(("클라우드 업로드·접근 권한", "NEEDS REVIEW",
                        "업로드는 사용자가 직접. 링크를 받기 전이라 업로드·공유 권한은 검증되지 않음"))
        self.log("prepare_upload", "", details=f"활성 {len(act)}개 원본 → {rel(self.upload)}",
                 corpus_version=self.corpus_version(m))
        return results

    # ── 팀원 위키 캐시 감사 (data/wiki_raw, 읽기만) ─────────────────────
    def audit_wiki_raw(self, src: Path | None = None) -> dict:
        """팀원 gen_wiki 실험이 실행 중 받은 위키 API 응답의 출처·원본·라이선스·중복을 감사한다.
        원본은 읽기만 하고 고치거나 지우지 않는다. 인덱싱하지 않는다. 네트워크를 쓰지 않는다."""
        src = src or ROOT / "data" / "wiki_raw"
        files, pages = [], {}
        for f in sorted(src.glob("*.json")):
            row = {"file": rel(f), "sha256": sha256_file(f)}
            try:
                j = json.loads(f.read_text(encoding="utf-8"))
            except ValueError:
                files.append({**row, "kind": "broken", "verdict": "제외", "reasons": "JSON 손상"})
                continue
            u = urllib.parse.urlparse(j.get("url", ""))
            q = dict(urllib.parse.parse_qsl(u.query))
            host_ok = u.scheme == "https" and u.netloc == "en.wikipedia.org" and u.path == "/w/api.php"
            kind = "search" if q.get("list") == "search" else ("extracts" if q.get("prop") == "extracts" else "other")
            row.update({"kind": kind, "api_url": j.get("url", ""), "host_ok": host_ok,
                        "retrieved_at": j.get("retrieved_at", ""), "query": q.get("srsearch", q.get("titles", ""))[:200]})
            if kind == "search":
                hits = (j.get("response", {}).get("query") or {}).get("search", [])
                row.update({"n_pages": len(hits), "verdict": "제외",
                            "reasons": "검색 결과 목록(제목·짧은 snippet)이라 문서 본문이 아님; 검색어는 gen_wiki가 dev 문항에서 "
                                       "LLM으로 만든 것 (평가 문항 기반)"})
            elif kind == "extracts":
                pgs = [pg for pg in (j.get("response", {}).get("query") or {}).get("pages", []) if pg.get("extract")]
                row.update({"n_pages": len(pgs), "verdict": "페이지별 판정 참고", "reasons": ""})
                for pg in pgs:
                    d = pages.setdefault(pg["pageid"], {"pageid": pg["pageid"], "title": pg["title"], "files": [],
                                                       "retrieved_at": j.get("retrieved_at", ""),
                                                       "extract_chars": len(pg["extract"]), "text": pg["extract"]})
                    d["files"].append(rel(f))
            else:
                row.update({"verdict": "제외", "reasons": "알 수 없는 요청 형식"})
            if not host_ok:
                row["verdict"], row["reasons"] = "제외", "지정 API(en.wikipedia.org/w/api.php)가 아님; " + row.get("reasons", "")
            files.append(row)
        page_rows = []
        for pid, d in sorted(pages.items(), key=lambda x: x[1]["title"]):
            hits = self.contamination(d["text"])
            strong = [h for h in hits if h["strong"]]
            reasons = ["도입부만 받음(exintro=1) — 전체 문서 아님", "판 번호(revid) 기록 없음",
                       "문서별 라이선스(rightsinfo) 기록 없음 (사이트 정책상 CC BY-SA 4.0이지만 수집 시점 기록 없음)",
                       "인용·외부 도입 틀 검사 불가 (틀 목록 없음)",
                       "선정 근거: gen_wiki가 dev 문항(공식 샘플·MMLU-Pro test 포함)에서 만든 검색어의 상위 결과 → "
                       "평가 문항 맞춤 수집 (사용자·TA 판단 필요)"]
            if len(d["files"]) > 1:
                reasons.append(f"중복 수집 {len(d['files'])}회")
            if strong:
                reasons.append("평가 문항과 크게 겹침: " + ", ".join(h["qid"] for h in strong[:3]))
            elif hits:
                reasons.append("평가 문항과 일부 겹침: " + ", ".join(h["qid"] for h in hits[:3]))
            page_rows.append({"pageid": pid, "title": d["title"], "extract_chars": d["extract_chars"],
                              "times_collected": len(d["files"]), "first_retrieved_at": d["retrieved_at"],
                              "files": " ".join(d["files"][:3]),
                              "verdict": "제외(평가 문항과 겹침)" if strong else "그대로 재사용 불가 — 재수집 후보(조건부)",
                              "reasons": "; ".join(reasons),
                              "reuse_path": "사용자·TA가 평가 문항 기반 선정을 허용하면 `corpus.py add-wiki \"제목\"`으로 전체 본문·판·"
                                            "라이선스·틀을 다시 받아 정식 절차 적용" if not strong else "사용 안 함"})
        self.review.mkdir(parents=True, exist_ok=True)
        fcols = ["file", "sha256", "kind", "api_url", "host_ok", "retrieved_at", "query", "n_pages", "verdict", "reasons"]
        write_csv(self.review / "wiki_raw_audit_files.csv", files, fcols)
        write_csv(self.review / "wiki_raw_audit_pages.csv", page_rows,
                  ["pageid", "title", "extract_chars", "times_collected", "first_retrieved_at", "files", "verdict",
                   "reasons", "reuse_path"])
        hashes = {}
        for r in files:
            hashes.setdefault(r["sha256"], []).append(r["file"])
        summary = {"files": len(files), "search": sum(r["kind"] == "search" for r in files),
                   "extracts": sum(r["kind"] == "extracts" for r in files),
                   "broken": sum(r["kind"] == "broken" for r in files), "host_ok": sum(bool(r.get("host_ok")) for r in files),
                   "no_timestamp": sum(not r.get("retrieved_at") for r in files),
                   "same_file_dups": sum(len(v) - 1 for v in hashes.values() if len(v) > 1),
                   "unique_pages": len(page_rows), "pages_collected_more_than_once": sum(r["times_collected"] > 1 for r in page_rows),
                   "pages_strong_overlap": sum(r["verdict"].startswith("제외") for r in page_rows),
                   "pages_some_overlap": sum("일부 겹침" in r["reasons"] for r in page_rows),
                   "reusable_as_is": 0}
        (self.review / "wiki_raw_audit_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2),
                                                                 encoding="utf-8")
        self.log("wiki_raw_audit", "", details=json.dumps(summary, ensure_ascii=False) + " (원본 수정·삭제·인덱싱 없음)")
        return summary

    # ── 감사 ──────────────────────────────────────────────────────────
    def audit(self) -> list[tuple[str, str, str, str]]:
        """(영역, 항목, PASS/FAIL/NEEDS REVIEW, 설명). 임베딩·LLM API를 부르지 않는다."""
        from .chroma_store import client
        out = []
        m = self.manifest()
        ext = {s: r for s, r in m.items() if r["category"] == "external"}
        act = {s: r for s, r in ext.items() if r["active"] == "true"}

        def add(area, item, res, why):
            out.append((area, item, res, why))

        # A. 무결성
        vers = read_csv(self.versions_p)
        recs = [(s, r["raw_file_path"], r["file_hash"]) for s, r in m.items() if r["raw_file_path"]] + \
               [(v["source_id"] + "@" + v["version"], v["raw_file_path"], v["file_hash"]) for v in vers]
        missing = sorted({s for s, pth, _ in recs if not (ROOT / pth).exists()})
        add("A 무결성", "Manifest·판 기록의 원본 파일이 모두 있음", "PASS" if not missing else "FAIL",
            ", ".join(missing) or f"현재 {len(m)}행 + 판 기록 {len(vers)}개 모두 존재 (삭제·교체된 자료의 원본 포함)")
        badhash = sorted({s for s, pth, h in recs if (ROOT / pth).exists() and sha256_file(ROOT / pth) != h})
        add("A 무결성", "원본 해시가 기록과 일치", "PASS" if not badhash else "FAIL", ", ".join(badhash) or "모두 일치")
        col = None
        names = [c.name for c in client(self.db).list_collections()] if self.db.exists() else []
        if self.cfg["collection"] in names:
            col = client(self.db).get_collection(self.cfg["collection"], embedding_function=None)
        db_docs, chunk_bad = {}, []
        if col is not None:
            for md in get_all(col, ["metadatas"])["metadatas"]:
                db_docs[md.get("source_id", md.get("doc_id"))] = db_docs.get(md.get("source_id", md.get("doc_id")), 0) + 1
                r = ext.get(md.get("source_id", ""))
                if r is None or r["active"] != "true" or md.get("version") != r["version_revision"]:
                    chunk_bad.append(md.get("doc_id"))
        same = set(db_docs) == set(act)
        add("A 무결성", "활성 Corpus(Chroma)와 Manifest 활성 목록 일치", "PASS" if same else "FAIL",
            f"Chroma {len(db_docs)}개 / Manifest 활성 {len(act)}개" + (
                "" if same else f", 차이 {sorted(set(db_docs) ^ set(act))}"))
        cnt_bad = [s for s in act if str(db_docs.get(s, 0)) != act[s]["chunk_count"]]
        add("A 무결성", "모든 청크가 source_id·판과 연결, 청크 수 일치",
            "PASS" if not chunk_bad and not cnt_bad else "FAIL",
            (f"연결 안 된 청크 {len(chunk_bad)}개 " if chunk_bad else "") + (f"청크 수 불일치 {cnt_bad}" if cnt_bad else "")
            or f"청크 {sum(db_docs.values())}개 모두 연결")
        known = {(ROOT / pth).resolve() for _, pth, _ in recs}
        orphans = [rel(p) for p in self.raw.rglob("*") if p.is_file() and p.resolve() not in known] \
            if self.raw.exists() else []
        add("A 무결성", "Manifest에 없는 원본 파일 없음", "PASS" if not orphans else "NEEDS REVIEW",
            ", ".join(orphans[:5]) or "없음")
        pdf = ROOT / "data" / "ewha.pdf"
        bad_idx, checked = [], []
        for name in ("ewha_fixed800", "ewha_article", "ewha_docparse"):
            mp = ROOT / "index" / name / "meta.json"
            if not mp.exists():
                if name == "ewha_fixed800":                      # Baseline v0 학칙 인덱스는 반드시 있어야 함
                    bad_idx.append(f"index/{name} 없음")
                continue
            checked.append(name)
            if json.loads(mp.read_text(encoding="utf-8")).get("source_sha256") != sha256_file(pdf):
                bad_idx.append(name)
        ewha_chroma = "없음"
        if "ewha_fixed800" in names:
            n = client(self.db).get_collection("ewha_fixed800", embedding_function=None).count()
            ewha_chroma = f"{n}개"
            if n != json.loads((ROOT / "index/ewha_fixed800/meta.json").read_text(encoding="utf-8"))["n_chunks"]:
                bad_idx.append("chroma ewha_fixed800 개수")
        add("A 무결성", "수업 제공 ewha.pdf ↔ 학칙 인덱스 일치", "PASS" if not bad_idx else "FAIL",
            ", ".join(bad_idx) or f"index {', '.join(checked)} 원본 해시 일치, Chroma ewha_fixed800 {ewha_chroma}")

        # B. 학문적 진실성
        strong, partial, pats, inactive_hits = [], [], [], []
        texts = []                                              # (이름, 텍스트, 활성 Corpus인가)
        if col is not None:
            got = get_all(col, ["documents", "metadatas"])
            texts += [(md.get("doc_id"), d, True) for d, md in zip(got["documents"], got["metadatas"])]
        from .doc_store import parse_file
        for s, r in ext.items():
            p = ROOT / r["raw_file_path"]
            if p.exists():
                try:
                    texts.append((f"{s} (원본)", "\n".join(pg.text for pg in parse_file(p).pages), r["active"] == "true"))
                except Exception as e:
                    partial.append(f"{s}: 원본을 읽지 못함 {e}")
        reviewed = {s_ for s_, r_ in ext.items() if "진실성 검토:" in r_.get("rights_basis", "")}
        removed = {s_ for s_, r_ in ext.items() if r_["ingestion_status"] == "removed"}
        reviewed_hits, removed_hits = [], []
        for who, t, is_active in texts:
            base_id = str(who).split(" ")[0].split("#")[0]
            if base_id in reviewed:
                reviewed_hits += [f"{base_id}↔{h['qid']}" for h in self.contamination(t)] + [f"{base_id}:{x}" for x in self.patterns(t)]
                continue
            if base_id in removed:
                removed_hits += [f"{base_id}↔{h['qid']}" for h in self.contamination(t)] + [f"{base_id}:{x}" for x in self.patterns(t)]
                continue
            for h in self.contamination(t):
                msg = f"{who} ↔ {h['qid']} 겹침 {h['overlap']}{' +정답 문구' if h['answer_text_present'] else ''}"
                if not is_active:
                    inactive_hits.append(msg)
                else:
                    (strong if h["strong"] else partial).append(msg)
            for lab in self.patterns(t):
                (pats if is_active else inactive_hits).append(f"{who}: {lab}")
        add("B 진실성", "활성 Corpus와 평가 문항(dev·test 샘플) 겹침 — 문제 덤프·문항-정답 쌍 자동 검사",
            "FAIL" if strong else ("NEEDS REVIEW" if partial else "PASS"),
            ("; ".join(strong[:5]) or "; ".join(partial[:5]) or
             f"활성 텍스트 {sum(1 for x in texts if x[2])}개, 평가 문항 {len(self._eval_index())}개와 8단어 연속 겹침 0건"))
        add("B 진실성", "진실성 표시를 검토 완료한 활성 자료", "PASS",
            (f"{sorted(set(reviewed_hits))[:6]} — 검토 기록(Manifest rights_basis의 '진실성 검토')으로 오탐 확인됨"
             if reviewed_hits else "해당 없음"))
        add("B 진실성", "최종 제외 자료 원본의 평가 문항 겹침·패턴 (Corpus·업로드에 없음)", "PASS",
            (f"{sorted(set(removed_hits))[:4]} — raw_sources/에 감사 기록용으로만 보관" if removed_hits else "해당 없음"))
        add("B 진실성", "보류·검토 대기 원본의 평가 문항 겹침 (Corpus·업로드에는 없음)",
            "NEEDS REVIEW" if inactive_hits else "PASS",
            ("; ".join(sorted(set(inactive_hits))[:5]) + " — raw_sources/에만 보관 중. 사용하지 않을 자료면 사람이 정리 결정")
            if inactive_hits else "없음")
        add("B 진실성", "정답표·문항 형식 패턴 (answer key, [ANSWER], (A)~(D) 묶음, MMLU 등)",
            "NEEDS REVIEW" if pats else "PASS", "; ".join(sorted(set(pats))[:8]) or "발견 0건")
        eval_h = {sha256_file(ROOT / f) for f in EVAL_FILES if (ROOT / f).exists()}
        leaked = [rel(p) for d in (self.raw, self.upload) if d.exists() for p in d.rglob("*")
                  if p.is_file() and sha256_file(p) in eval_h]
        add("B 진실성", "평가 파일이 원본·업로드 폴더에 없음", "PASS" if not leaked else "FAIL", ", ".join(leaked) or "없음")
        noprov = [s for s, r in act.items() if any(str(r[k]).lower() in UNKNOWN for k in
                                                   ("original_url", "retrieval_date", "selection_basis"))]
        pend = [s for s, r in ext.items() if r["active"] != "true" and r["ingestion_status"] != "removed"]
        add("B 진실성", "출처 불명확·권리 검토 누락 자료", "FAIL" if noprov else ("NEEDS REVIEW" if pend else "PASS"),
            (f"활성인데 출처 누락: {noprov}" if noprov else "") or
            (f"검토 대기·보류 {len(pend)}개 (인덱싱 안 됨): {pend[:5]}" if pend else "없음"))
        targeted = [s for s, r in ext.items() if re.search(
            r"(?i)\b(dev|devset|dev_all|dev_mmlu|test_samples?|eval|evaluation)\b|평가\s*문항(?!과\s*무관)|오답|문항\s*분석|기출|M-[A-Z]{3}-\d+|S-\d{3}",
            r["selection_basis"])]
        add("B 진실성", "평가 문항을 보고 고른 자료", "NEEDS REVIEW" if targeted else "PASS",
            (f"{targeted} — 평가 문항 맞춤 수집은 과적합·부정 소지가 있어 사람·TA 판단 필요" if targeted else
             "selection_basis에 평가 문항 기반 수집 표시 없음"))
        add("B 진실성", "자동 검사로 못 잡는 부정 자료 (바꿔 쓴 해설·정답 요약 등)",
            "NEEDS REVIEW" if act else "PASS",
            "자동 검사는 모든 부정 자료를 잡지 못함 → 활성 자료를 사람이 훑어볼 것" if act else "활성 외부 자료 0개")
        wr = ROOT / "data" / "wiki_raw"
        if wr.exists():
            sm = self.review / "wiki_raw_audit_summary.json"
            sm = json.loads(sm.read_text(encoding="utf-8")) if sm.exists() else None
            add("B 진실성", "팀원 위키 캐시 data/wiki_raw (이 도구 관리 밖, 활성 Corpus 아님)", "NEEDS REVIEW",
                (f"감사함: 파일 {sm['files']}개(검색 결과 {sm['search']}, 도입부 {sm['extracts']}), 고유 문서 {sm['unique_pages']}개, "
                 f"그대로 재사용 가능 {sm['reusable_as_is']}개, 평가 문항과 크게 겹침 {sm['pages_strong_overlap']}개 → "
                 "review/wiki_raw_audit_*.csv. " if sm else "아직 감사 안 함 (corpus.py audit-wiki-raw). ") +
                "평가 문항 기반 검색으로 모은 자료라 사용 여부는 사용자·TA 판단. 최종 시스템이 gen_wiki를 쓰면 이 원본도 "
                "업로드·README 기재·CC BY-SA 저작자 표시 대상")
        if any(s_.startswith("wiki-") for s_ in act):
            add("C 저작권", "템플릿 없이 본문에 섞인 인용문 (잔여 위험)", "NEEDS REVIEW",
                "인용·외부 도입 틀이 있는 문서는 제외했지만, 틀 없이 본문에 들어간 인용문은 자동 탐지 불가 → 사람이 표본 확인")
        lic = ROOT / "LICENSE"
        add("C 저작권", "프로젝트 코드 라이선스와 위키 콘텐츠 라이선스 구분",
            "NEEDS REVIEW" if not lic.exists() else "PASS",
            ("코드 라이선스 미지정 (저장소에 LICENSE 없음 → 팀 결정). " if not lic.exists() else "LICENSE 있음. ") +
            "위키 콘텐츠는 CC BY-SA 4.0으로 따로 고지 (corpus/LICENSE_NOTICE.md)")

        # C. 저작권
        unlic = [s for s, r in act.items() if r["rights_status"] != "approved" or any(
            str(r[k]).lower() in UNKNOWN for k in ("license_name", "license_version", "license_url", "license_evidence"))]
        add("C 저작권", "활성 자료의 라이선스 확인", "PASS" if not unlic else "FAIL",
            ", ".join(unlic) or f"활성 {len(act)}개 모두 approved·라이선스 기록")
        nore = [s for s, r in act.items() if r["redistribution_permission"] not in ("yes", "yes_with_conditions")]
        add("C 저작권", "재배포 제한 자료가 활성 Corpus에 없음 (원본 클라우드 공유 가능)", "PASS" if not nore else "FAIL",
            ", ".join(nore) or "없음")
        attr = (self.base / "ATTRIBUTION.md").read_text(encoding="utf-8") if (self.base / "ATTRIBUTION.md").exists() else ""
        noattr = [s for s, r in act.items() if r["title"] not in attr or str(r["attribution_requirements"]).lower()
                  in UNKNOWN]
        add("C 저작권", "저작자 표시 의무 기록 (ATTRIBUTION.md)", "PASS" if not noattr else "FAIL",
            ", ".join(noattr) or f"활성 {len(act)}개 모두 기재")
        open_items = [s for s, r in ext.items() if r["ingestion_status"] != "removed" and any(
            it["verdict"] not in OK_VERDICTS for it in self.rights_items(s, r["version_revision"]).values())]
        add("C 저작권", "권리 항목 '추가 확인 필요'가 남은 자료", "NEEDS REVIEW" if open_items else "PASS",
            f"{open_items} (인덱싱 안 됨)" if open_items else "없음")
        pol = self.policy().get("wikipedia_api", {})
        pol_open = [k for k, it in pol.get("items", {}).items() if it.get("verdict") not in OK_VERDICTS]
        add("C 저작권", "위키백과 정책 승인 상태", "PASS" if pol.get("enabled") and not pol_open else "NEEDS REVIEW",
            f"enabled={pol.get('enabled')}, 확인 필요 항목 {pol_open or '없음'}"
            + (f", 서명 {pol.get('signed_off_by')} {pol.get('signed_off_at')}" if pol.get("enabled") else
               " → 위키 자료는 사람 승인 전까지 인덱싱되지 않음"))
        if any(s.startswith("wiki-") for s in act):
            add("C 저작권", "가공물(청크·인덱스) ShareAlike 고지", "NEEDS REVIEW",
                "최종 ZIP에 위키 텍스트가 든 인덱스가 들어가면 CC BY-SA 4.0 고지·ATTRIBUTION.md 동봉 필요")
        contact, where = ua_contact(self.cfg)
        okc = bool(contact) and valid_contact(contact)
        add("C 저작권", "Wikimedia User-Agent 정책 (연락처 포함)", "PASS" if okc else "NEEDS REVIEW",
            f"연락처 설정됨 ({where}, 값은 기록하지 않음). 코드에 하드코딩하지 않음" if okc else
            "연락처 없음 → 위키 요청 차단 중. 이메일·연락 가능한 웹사이트·위키 사용자 중 실제 연락처를 .env의 WIKI_UA_CONTACT에")
        readme = ""
        for cand in (ROOT / "README.md", self.readme_p):           # 제출 README(루트) 우선
            if cand.exists() and CLOUD_BEGIN in cand.read_text(encoding="utf-8"):
                readme = cand.read_text(encoding="utf-8")
                break
        link = readme.split(CLOUD_BEGIN)[1].split(CLOUD_END)[0].strip() if CLOUD_BEGIN in readme else ""
        add("C 저작권", "클라우드 폴더 링크·채점자 접근 권한", "NEEDS REVIEW",
            "README에 링크 미입력" if not re.match(r"https?://", link) else
            "링크는 입력됨. 로그인 없이 열람·다운로드되는지 사람이 직접 확인해야 함 (자동 검증 안 함)")

        # D. 재현성
        env = self.write_environment()
        add("D 재현성", "패키지·버전 기록", "PASS", f"{rel(self.base / 'environment.json')}, "
            f"{rel(self.base / 'requirements-corpus.txt')} (Python {env['python']}, chromadb {env['packages']['chromadb']})")
        req = (ROOT / "requirements.txt").read_text(encoding="utf-8") if (ROOT / "requirements.txt").exists() else ""
        add("D 재현성", "팀 requirements.txt에 chromadb", "PASS" if "chromadb" in req else "NEEDS REVIEW",
            "포함" if "chromadb" in req else "없음 — 팀 공용 파일이라 직접 고치지 않음. 팀 합의 후 추가 필요")
        abs_hits = []
        pat = re.compile("(" + "/" + "Users/|/" + "home/|[A-Z]:" + r"\\\\" + ")")
        for p in list((ROOT / "rag").rglob("*.py")) + list((ROOT / "scripts").rglob("*.py")) + [ROOT / "run.py"]:
            for i, line in enumerate(p.read_text(encoding="utf-8").splitlines(), 1):
                if pat.search(line):
                    abs_hits.append(f"{rel(p)}:{i}")
        bad_paths = [s for s, r in m.items() if r["raw_file_path"].startswith("/")]
        add("D 재현성", "로컬 절대경로 의존 없음 (코드·Manifest)", "PASS" if not abs_hits and not bad_paths else "FAIL",
            ", ".join(abs_hits + bad_paths) or "rag/·scripts/·run.py·Manifest 모두 상대 경로")
        # 로그·기록 파일의 로컬 절대경로 (오류 traceback 등). URL 경로 안의 home 디렉터리 표기는 제외 (앞 글자가 경로 문자면 무시)
        local = re.compile("(?<![\\w.:/-])(" + "/" + "Users/|/" + "home/)[A-Za-z]")
        log_hits = []
        scan = [ROOT / "records", ROOT / "corpus"]
        skip = {ROOT / "corpus" / "raw_sources", ROOT / "corpus" / "rights_evidence", ROOT / "corpus" / "hold_archive"}
        for top in scan:
            for f in top.rglob("*"):
                if not f.is_file() or f.suffix not in (".log", ".md", ".csv", ".json", ".jsonl", ".txt") or any(sk in f.parents for sk in skip):
                    continue
                try:
                    if local.search(f.read_text(encoding="utf-8", errors="ignore")):
                        log_hits.append(rel(f))
                except OSError:
                    pass
        for f in [ROOT / "README.md", ROOT / "HANDOFF.md", ROOT / "CLAUDE.md"]:
            if f.exists() and local.search(f.read_text(encoding="utf-8")):
                log_hits.append(rel(f))
        add("D 재현성", "로컬 절대경로 없음 (로그·기록: records/·corpus/·README·HANDOFF·CLAUDE.md)", "PASS" if not log_hits else "FAIL",
            ", ".join(log_hits[:10]) or "없음 (rag.safe_log가 traceback 경로를 상대 경로로 바꿈)")
        ver = self.corpus_version(m)
        snap = self.snaps / ver
        if ver == "ext-empty":
            add("D 재현성", "현재 Corpus의 임베딩 스냅샷 (API 없이 복원)", "PASS", "활성 외부 자료 0개 (복원할 것 없음)")
        elif not (snap / "meta.json").exists():
            add("D 재현성", "현재 Corpus의 임베딩 스냅샷 (API 없이 복원)", "FAIL", f"{rel(snap)} 없음 → sync 필요")
        else:
            import tempfile
            from .chroma_store import client as cl
            tmp = Path(tempfile.mkdtemp())
            try:
                n = self.restore(ver, tmp)
                vecs = np.load(snap / "vectors.npy")
                a = cl(self.db).get_collection(self.cfg["collection"], embedding_function=None)
                b = cl(tmp).get_collection(self.cfg["collection"], embedding_function=None)
                qs = vecs[:: max(1, len(vecs) // 20)][:20]
                k = min(5, n)

                def scores(col, q):                          # 같은 점수(동점) 순서 차이는 같은 결과로 본다
                    return np.round(1 - np.asarray(col.query(query_embeddings=[q], n_results=k)["distances"][0]), 5)
                unit = vecs / np.maximum(np.linalg.norm(vecs, axis=1, keepdims=True), 1e-12)   # 전수 cosine (벡터 길이와 무관)

                def exact(q):
                    return np.round(np.sort(unit @ (q / max(float(np.linalg.norm(q)), 1e-12)))[::-1][:k], 5)
                bad = [(scores(a, q).tolist(), scores(b, q).tolist(), exact(q).tolist())
                       for q in qs if not (np.allclose(scores(a, q), scores(b, q), atol=1e-4) and
                                           np.allclose(scores(a, q), exact(q), atol=1e-4))]
                same = not bad
                add("D 재현성", "현재 Corpus의 임베딩 스냅샷 (API 없이 복원)",
                    "PASS" if same and n == a.count() else "FAIL",
                    f"{rel(snap)}에서 빈 DB로 복원 {n}개, 질의 {len(qs)}개 Top-{k} 점수가 현재 DB·전수 검색과 일치 {same}"
                    + (f" | 첫 불일치(현재/복원/전수): {bad[0]}" if bad else ""))
            finally:
                shutil.rmtree(tmp, ignore_errors=True)
        try:
            plan = self.plan_embedding() if col is not None else {"to_embed_chunks": 0}
            add("D 재현성", "원본에서 다시 만들 때 새 임베딩 필요량", "PASS" if plan["to_embed_chunks"] == 0 else
                "NEEDS REVIEW", "0청크 (모든 청크 벡터가 현재 DB·스냅샷에 있음 → API 없이 재구축)"
                if plan["to_embed_chunks"] == 0 else f"{plan} — sync 전")
        except Exception as e:
            add("D 재현성", "원본에서 다시 만들 때 새 임베딩 필요량", "NEEDS REVIEW", f"계산 실패: {e}")
        gi = (ROOT / ".gitignore").read_text(encoding="utf-8") if (ROOT / ".gitignore").exists() else ""
        key = _env_key()
        leaks = []
        for p in self.base.rglob("*"):
            if p.is_file() and p.suffix in (".csv", ".json", ".md", ".txt", ".jsonl"):
                t = p.read_text(encoding="utf-8", errors="ignore")
                if (key and key in t) or any(rx.search(t) for rx in SECRET_PATTERNS):
                    leaks.append(rel(p))
        add("D 재현성", "API 키 없이 제출 준비 가능·키 유출 없음",
            "PASS" if ".env" in gi and not leaks else "FAIL",
            (f"키 흔적: {leaks}" if leaks else "corpus/ 안에 키 없음") + ("; .env는 .gitignore에 있음" if ".env" in gi else
                                                                        "; .env가 .gitignore에 없음")
            + "; 이 감사·prepare-upload는 API 키 없이 실행됨 (임베딩·LLM 호출 0회)")
        add("D 재현성", "재임베딩 시 벡터 동일성", "NEEDS REVIEW",
            "같은 원본·설정이어도 API로 다시 임베딩하면 모델·API 버전에 따라 벡터가 달라질 수 있음 → 비교 실험은 "
            "index_snapshots/의 벡터로 복원해서 할 것")
        self._write_report(out, m, ver)
        self.log("audit", "", details=" / ".join(f"{k}={sum(1 for o in out if o[2] == k)}"
                                                 for k in ("PASS", "FAIL", "NEEDS REVIEW")), corpus_version=ver)
        return out

    def _write_report(self, out, m, ver) -> None:
        ext = [r for r in m.values() if r["category"] == "external"]
        lines = ["# 외부 자료 감사 보고서 (audit_report.md)", "",
                 f"- 생성: {now()} · `python scripts/corpus.py audit` (임베딩·LLM API 호출 0회)",
                 f"- 현재 Corpus 버전: `{ver}` · 컬렉션 `{self.cfg['collection']}` · DB `{rel(self.db)}`",
                 f"- 외부 자료 {len(ext)}개 (활성 {sum(r['active'] == 'true' for r in ext)}, "
                 f"검토 대기 {sum(r['ingestion_status'] == 'pending_review' for r in ext)}, "
                 f"보류 {sum(r['ingestion_status'] == 'on_hold' for r in ext)}, "
                 f"삭제 {sum(r['ingestion_status'] == 'removed' for r in ext)})",
                 "- 결과: " + " · ".join(f"{k} {sum(1 for o in out if o[2] == k)}" for k in ("PASS", "FAIL", "NEEDS REVIEW")),
                 "", "자동 검사는 모든 부정 자료·저작권 문제를 잡을 수 없다. NEEDS REVIEW는 사람이 확인해야 하는 항목이다.", ""]
        area = None
        for a, item, res, why in out:
            if a != area:
                lines += ["", f"## {a}", "", "| 항목 | 결과 | 설명 |", "|---|---|---|"]
                area = a
            lines.append(f"| {item} | **{res}** | {str(why).replace('|', '/')} |")
        (self.base / "audit_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


LICENSE_NOTICE = """# 라이선스 고지 (LICENSE_NOTICE)

scripts/corpus.py가 자동으로 만든다. 프로젝트 코드의 라이선스와 외부 콘텐츠(위키백과)의 라이선스는 서로 다르다.

## 1. 무엇에 어떤 라이선스가 적용되나

| 대상 | 라이선스 |
|---|---|
| 프로젝트 코드 (run.py, rag/, scripts/ 등) | {code_license} |
| 수업 제공 ewha.pdf와 그 파생 인덱스 (index/ewha_*, chroma_db의 ewha_fixed800) | 수업 제공 자료 — 이 고지의 대상이 아님 |
| 위키백과 원본 API 응답 (corpus/raw_sources/wikipedia/, corpus/upload/wiki-*/) | CC BY-SA 4.0 (수정하지 않은 원본) |
| 위키백과 가공 텍스트 (chroma_db의 {collection} 컬렉션, corpus/index_snapshots/*/chunks.jsonl) | CC BY-SA 4.0 (동일조건변경허락: 공유할 때 같은 라이선스로) |
| 위키백과 텍스트의 임베딩 벡터 (corpus/index_snapshots/*/vectors.npy, Chroma 내부) | 저작권상 지위를 확정할 수 없어 보수적으로 CC BY-SA 4.0 조건으로 취급 |

## 2. 위키백과 콘텐츠

- 출처: Wikipedia, The Free Encyclopedia (https://en.wikipedia.org). 수집: MediaWiki API https://en.wikipedia.org/w/api.php
- 라이선스: Creative Commons Attribution-ShareAlike 4.0 International (CC BY-SA 4.0), https://creativecommons.org/licenses/by-sa/4.0/
  위키백과 본문은 CC BY-SA 4.0과 GFDL 이중 라이선스이고 이용약관상 둘 중 하나만 따라도 된다. 이 프로젝트는 CC BY-SA 4.0을 따른다.
- 저작자 표시: 문서마다 원문 URL, 판 번호(revision), 편집 역사 URL(저자 목록)을 ATTRIBUTION.md에 적었다.
- 변경 사항: (1) API의 일반 텍스트 추출(explaintext)로 서식·이미지·표 구조가 빠짐 (2) 출처가 공유저작물로 확인되지 않은 인용 구간을
  " [quotation omitted] "로 바꿈 (기록: corpus/processed/*.json) (3) {chunker}로 분할 (4) {model}로 임베딩.
  원본 API 응답은 수정하지 않고 보관했다.
- 이 프로젝트는 위키백과·위키미디어 재단·저자들의 보증이나 후원을 받지 않았다.
- 인용문·외부 문헌 도입 틀이 있는 문서는 Corpus에서 빼서 검토 대상으로 남겼다. 틀 없이 본문에 섞인 인용문은 자동으로 걸러지지 않았을 수 있다.
- 현재 Corpus에 든 위키백과 문서: {n_wiki}개 (목록: ATTRIBUTION.md)
"""


UA_HELP = ("Wikimedia User-Agent 정책상 위키 API 요청에는 연락처가 필요하다 (없으면 차단될 수 있음). 정책이 허용하는 연락처: "
           "이메일, 연락 가능한 웹사이트, 또는 위키 사용자 '(wikipedia:en; User:<계정>)'. 실제로 연락되는 것만 쓰고 임의로 만들지 않는다.\n"
           "설정 (코드에 넣지 않음, 다음 중 하나):\n"
           "  1) 프로젝트 루트 .env (git 제외) 에 한 줄: WIKI_UA_CONTACT=<연락처>\n"
           "  2) 환경변수 WIKI_UA_CONTACT\n"
           "  3) python scripts/corpus.py set-contact \"<연락처>\"  (= .env에 기록)\n"
           "  연락처 예: team@example.org / https://example.org/project / wikipedia:en; User:ProjectAccount\n"
           "최종 User-Agent: NLP-course-RAG-bot/0.1 (<연락처>) python-urllib/3.12")
UA_CONTACT_RE = re.compile(r"^[^@\s;()]+@[^@\s;()]+\.[A-Za-z]{2,}$|^https?://\S+$|^(\w[\w:.-]*;\s*)?User:\S.*$")


def ua_contact(cfg: dict) -> tuple[str, str]:
    """(연락처, 출처). .env의 WIKI_UA_CONTACT → 환경변수 → corpus_config.json 순서. 값은 출력하지 않는다."""
    envf = ROOT / ".env"
    if envf.exists():
        for line in envf.read_text(encoding="utf-8").splitlines():
            if line.strip().startswith("WIKI_UA_CONTACT="):
                v = line.split("=", 1)[1].strip().strip("'\"")
                if v:
                    return v, ".env"
    if os.environ.get("WIKI_UA_CONTACT"):
        return os.environ["WIKI_UA_CONTACT"].strip(), "환경변수"
    return (cfg.get("user_agent_contact") or "").strip(), "corpus_config.json"


def valid_contact(c: str) -> bool:
    parts = [x.strip() for x in c.split(";") if x.strip()] if not re.search(r"User:", c) else [c.strip()]
    return bool(parts) and all(UA_CONTACT_RE.match(x) for x in parts)


def wiki_user_agent(cfg: dict) -> str:
    contact, _ = ua_contact(cfg)
    if not contact or not valid_contact(contact):
        raise SystemExit(UA_HELP)
    return f"{cfg.get('user_agent', 'NLP-course-RAG-bot/0.1')} ({contact}) python-urllib/{sys.version_info[0]}.{sys.version_info[1]}"


QUOTE_TPL = re.compile(r"^Template:(Quote|Blockquote|Block quote|Cquote|Quote box|Quotation|Rquote|Bquote|Quote frame|"
                       r"Poem quote|Verse translation|Pull quote|Centered pull quote|Quote text|Lyrics|Quote2)$", re.I)
IMPORT_TPL = re.compile(r"^Template:(Include-|PD-|(Cite )?(EB1911|EB9|DNB|Catholic Encyclopedia|Jewish Encyclopedia|"
                        r"Americana|NIE|Collier's|Nuttall|Chambers)|Source-attribution|Free-content attribution|"
                        r"CC-notice|Citation-attribution|Wikisource1911Enc|Cite wikisource)", re.I)


def templates_in(body: dict) -> list[str]:
    out = []
    for tr in body.get("templates_responses") or []:
        for pg in (tr.get("response", {}).get("query") or {}).get("pages", []):
            out += [t["title"] for t in pg.get("templates", [])]
    return out


def third_party_templates(names: list[str]) -> list[str]:
    """인용문·외부 문헌 도입 텍스트를 나타내는 틀. 있으면 그 문서는 자동 승인하지 않는다."""
    return sorted({n for n in names if QUOTE_TPL.match(n) or IMPORT_TPL.match(n)})


def metered_embedder():
    """Upstage 임베딩 응답의 usage 토큰을 모아 실제 비용을 기록하기 위한 래퍼 (rag/embeddings.py는 수정하지 않음)."""
    from .embeddings import UpstageEmbedder

    class MeteredUpstageEmbedder(UpstageEmbedder):
        def __init__(self, *a, **k):
            super().__init__(*a, **k)
            self.tokens, self.requests = 0, 0

        def _embed(self, texts, model):
            out = []
            for i in range(0, len(texts), self.batch_size):
                resp = self.client.embeddings.create(model=model, input=texts[i:i + self.batch_size],
                                                     encoding_format="float")
                out.extend(item.embedding for item in sorted(resp.data, key=lambda d: d.index))
                u = getattr(resp, "usage", None)
                self.tokens += int(getattr(u, "total_tokens", 0) or getattr(u, "prompt_tokens", 0) or 0)
                self.requests += 1
            return np.asarray(out, dtype=np.float32)          # Baseline v0: 자체 정규화 없음

    return MeteredUpstageEmbedder()


def _ver(pkg: str) -> str:
    try:
        return importlib_metadata.version(pkg)
    except importlib_metadata.PackageNotFoundError:
        return "not installed"


def _env_key() -> str:
    """.env의 실제 키 값 (유출 검사용으로만 쓰고 절대 출력하지 않는다)."""
    p = ROOT / ".env"
    if not p.exists():
        return os.environ.get("UPSTAGE_API_KEY", "")
    for line in p.read_text(encoding="utf-8").splitlines():
        k, _, v = line.partition("=")
        if "API_KEY" in k.upper() and not line.strip().startswith("#"):
            v = v.strip().strip("'\"")
            if len(v) >= 12:
                return v
    return ""


def refresh_evidence(evid_dir: Path, cfg: dict) -> list[dict]:
    """라이선스·약관 근거 페이지를 다시 받아 저장 (요청 URL·시각·해시 기록)."""
    evid_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for name, src in EVIDENCE_SOURCES.items():
        if isinstance(src, tuple):
            host, params = src
            url = f"https://{host}/w/api.php?" + urllib.parse.urlencode(sorted({**params, "format": "json",
                                                                                 "formatversion": 2}.items()))
        else:
            url = src
        try:
            b = http_get(url, wiki_user_agent(cfg) if isinstance(src, tuple) else cfg.get("user_agent", "NLP-course-RAG-project/0.1"))
            (evid_dir / name).write_bytes(b)
            rows.append({"file": name, "url": url, "retrieved_at": now(), "sha256": hashlib.sha256(b).hexdigest(),
                         "bytes": len(b), "status": "ok"})
        except Exception as e:
            rows.append({"file": name, "url": url, "retrieved_at": now(), "sha256": "", "bytes": 0,
                         "status": f"error: {e}"})
        time.sleep(1.0)
    write_csv(evid_dir / "evidence_index.csv", rows, ["file", "url", "retrieved_at", "sha256", "bytes", "status"])
    return rows
