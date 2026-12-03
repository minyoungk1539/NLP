"""외부 문서 DB (로컬 Chroma). 문서 단위로 추가·수정·삭제하고, 바뀐 문서만 다시 임베딩한다.

구조
  data/external/              원본 폴더 = 클라우드에 올릴 '청킹·임베딩 전 원본'. 하위 폴더는 자유 (pdf/, txt/, wikipedia/ …)
  data/external/sources.json  문서별 출처 URL·수집 날짜·메모 (README 규칙: 원 출처 URL + 수집 날짜)
  chroma_db/                  Chroma DB 폴더. 이 모듈은 컬렉션 'external'만 다룬다 (학칙 컬렉션 ewha_*는 건드리지 않음)

동작 (sync)
  - 원본 폴더와 DB를 비교: 새 파일 = 추가, 내용(sha256)이 바뀐 파일 = 수정, 없어진 파일 = 삭제, 나머지 = 그대로
  - 추가·수정된 문서만 청킹 → 임베딩. 다른 문서의 벡터는 읽지도 다시 만들지도 않는다
  - 수정된 문서 안에서도 글자가 똑같은 청크는 이전 벡터를 재사용하고, 새 글자 청크만 임베딩한다

ID
  문서 ID = data/external 기준 상대 경로 (예: wikipedia/Neoteny.json)
  청크 ID = <문서 ID>#c0000

지원 형식: .pdf (쪽별 텍스트), .txt / .md, .json (위키백과 api.php 응답 저장본: prop=extracts)
청킹·임베딩: Baseline과 같은 고정 800/150 청킹, solar-embedding-2 (passage). 거리 cosine.
"""
from __future__ import annotations

import json
import re
import shutil
import time
import urllib.parse
import urllib.request
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from . import config
from .chroma_store import CHROMA_DIR, SPACE, client, get_all
from .corpus import Chunk, Page, chunk_fixed, file_sha256, load_pages
from .index import Hit

EXT_DIR = config.DATA_DIR / "external"
SOURCES_FILE = "sources.json"
COLLECTION = "external"
SUPPORTED = (".pdf", ".txt", ".md", ".json")
WIKI_API = "https://en.wikipedia.org/w/api.php"
USER_AGENT = "NLP-course-RAG-project/0.1 (educational use)"


def _scalar(extra: dict) -> dict:
    """Chroma metadata는 str·int·float·bool만 된다 (None 불가)."""
    return {k: (v if isinstance(v, (str, int, float, bool)) else json.dumps(v, ensure_ascii=False))
            for k, v in extra.items() if v is not None}


def _sig(extra: dict | None) -> str:
    import hashlib
    return hashlib.sha256(json.dumps(_scalar(extra or {}), sort_keys=True, ensure_ascii=False).encode()).hexdigest()[:16]


@dataclass
class ParsedDoc:
    title: str
    source_type: str
    pages: list[Page]
    source_url: str = ""
    collected_at: str = ""


def parse_file(path: Path) -> ParsedDoc:
    ext = path.suffix.lower()
    if ext == ".pdf":
        return ParsedDoc(path.stem, "pdf", [p for p in load_pages(path, strip_headers=False) if p.text])
    if ext in (".txt", ".md"):
        return ParsedDoc(path.stem, ext[1:], [Page(1, path.read_text(encoding="utf-8", errors="replace").strip())])
    if ext == ".json":
        j = json.loads(path.read_text(encoding="utf-8"))
        resp = j.get("response", j)
        page = next((p for p in (resp.get("query") or {}).get("pages") or [] if p.get("extract")), None)
        if page is None:
            raise ValueError(f"{path.name}: 위키백과 api.php 응답(prop=extracts) 형식이 아니다")
        url = "https://en.wikipedia.org/wiki/" + urllib.parse.quote(page["title"].replace(" ", "_"))
        return ParsedDoc(page["title"], "wikipedia", [Page(1, page["extract"].strip())], url, j.get("retrieved_at", ""))
    raise ValueError(f"지원하지 않는 형식: {path.name} (지원: {', '.join(SUPPORTED)})")


def fetch_wikipedia(title: str, dest_dir: Path) -> Path:
    """위키백과 문서 1개 전체 본문을 api.php로 받아 원본 응답 그대로 저장 (요청 URL·수집 시각 포함)."""
    params = {"action": "query", "prop": "extracts", "explaintext": 1, "redirects": 1, "titles": title,
              "format": "json", "formatversion": 2}
    url = WIKI_API + "?" + urllib.parse.urlencode(sorted(params.items()))
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=60) as r:
        resp = json.loads(r.read().decode("utf-8"))
    page = (resp.get("query") or {}).get("pages", [{}])[0]
    if page.get("missing") or not page.get("extract"):
        raise ValueError(f"위키백과에 '{title}' 문서가 없거나 본문이 비어 있다")
    dest_dir.mkdir(parents=True, exist_ok=True)
    path = dest_dir / (re.sub(r'[\\/:*?"<>|]', "_", page["title"]).replace(" ", "_") + ".json")
    path.write_text(json.dumps({"url": url, "retrieved_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "response": resp},
                               ensure_ascii=False), encoding="utf-8")
    return path


class DocStore:
    """청킹·임베딩·Chroma 저장 엔진.

    - 실제 Corpus 관리는 rag/corpus_manager.py가 한다: 권리 검토를 통과한 자료 목록만 apply()로 넘긴다.
    - root(폴더 동기화: sync/add_files/remove)는 시험용으로만 남겨 둔 기능이라 root를 직접 줘야 쓸 수 있다
      (폴더에 넣기만 하면 권리 검토 없이 인덱싱되므로 실제 Corpus에는 쓰지 않는다).
    """

    def __init__(self, root: str | Path | None = None, db: str | Path = CHROMA_DIR, collection: str = COLLECTION,
                 embedder=None, size: int = config.DEFAULT_CHUNK_SIZE, overlap: int = config.DEFAULT_CHUNK_OVERLAP,
                 embedder_id: str | None = None):
        if collection.lower().startswith("ewha"):
            raise SystemExit(f"'{collection}'은 학칙 컬렉션 이름이라 외부 문서 관리에 쓸 수 없다")
        self.root = Path(root) if root is not None else None
        if self.root is not None:
            self.root.mkdir(parents=True, exist_ok=True)
        self.cache: dict[str, np.ndarray] = {}                  # 글자 → 벡터 (스냅샷에서 채우면 API 없이 재구축)
        self._emb = embedder
        self.embedder_id = embedder_id or (embedder.model_id if embedder is not None else "solar-embedding-2")
        self.size, self.overlap = size, overlap
        self.chunker = f"fixed {size}/{overlap}"
        self.client = client(db)
        self.col = self.client.get_or_create_collection(
            collection, configuration={"hnsw": {"space": SPACE}}, embedding_function=None,
            metadata={"kind": "external_docs", "chunker": self.chunker, "embedder": self.embedder_id})
        md = self.col.metadata or {}
        if (md.get("chunker"), md.get("embedder")) != (self.chunker, self.embedder_id):
            raise SystemExit(f"컬렉션 '{collection}'은 {md.get('chunker')} / {md.get('embedder')}로 만들어졌다. "
                             f"지금 설정({self.chunker} / {self.embedder_id})과 섞으면 검색이 틀어지므로 멈춘다")
        self.stats = {"embedded_chunks": 0, "embedded_chars": 0, "reused_chunks": 0}

    @property
    def emb(self):
        if self._emb is None:
            from .embeddings import UpstageEmbedder
            self._emb = UpstageEmbedder()
        return self._emb

    # ── 출처 기록 ─────────────────────────────────────────────────────
    def sources(self) -> dict:
        p = self.root / SOURCES_FILE
        return json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}

    def set_source(self, doc_id: str, url: str = "", collected_at: str = "", note: str = "") -> None:
        s = self.sources()
        cur = s.get(doc_id, {})
        cur.update({k: v for k, v in {"url": url, "collected_at": collected_at, "note": note}.items() if v})
        s[doc_id] = cur
        (self.root / SOURCES_FILE).write_text(json.dumps(s, ensure_ascii=False, indent=2), encoding="utf-8")

    # ── 상태 ──────────────────────────────────────────────────────────
    def docs_on_disk(self) -> dict[str, Path]:
        out = {}
        for p in sorted(self.root.rglob("*")):
            rel = p.relative_to(self.root)
            if (p.is_file() and p.suffix.lower() in SUPPORTED and p.name != SOURCES_FILE
                    and not any(part.startswith(".") for part in rel.parts)):
                out[rel.as_posix()] = p
        return out

    def docs_in_db(self) -> dict[str, dict]:
        out: dict[str, dict] = {}
        for md in get_all(self.col, ["metadatas"])["metadatas"]:
            d = out.setdefault(md["doc_id"], {"sha": md["doc_sha256"], "chunks": 0, "title": md["title"],
                                              "source_type": md["source_type"], "source_url": md["source_url"],
                                              "collected_at": md["collected_at"]})
            d["chunks"] += 1
        return out

    def plan(self) -> dict[str, list[str]]:
        disk, db = self.docs_on_disk(), self.docs_in_db()
        changed = [d for d in disk if d in db and file_sha256(disk[d]) != db[d]["sha"]]
        return {"added": [d for d in disk if d not in db], "changed": changed,
                "removed": [d for d in db if d not in disk],
                "unchanged": [d for d in disk if d in db and d not in changed]}

    # ── 반영 ──────────────────────────────────────────────────────────
    def sync(self) -> dict:
        if self.root is None:
            raise SystemExit("폴더 동기화는 시험용이다 (root 필요). 실제 Corpus는 scripts/corpus.py를 쓴다")
        p = self.plan()
        disk = self.docs_on_disk()
        for d in p["removed"]:
            self.col.delete(where={"doc_id": d})
        for d in p["added"] + p["changed"]:
            self._index(d, disk[d])
        return p

    def apply(self, desired: dict[str, tuple[Path, dict]]) -> dict[str, list[str]]:
        """컬렉션을 정확히 desired(문서 ID → (원본 경로, 추가 metadata))로 맞춘다.

        - 없던 문서: 청킹·임베딩 / 원본 해시가 바뀐 문서: 그 문서만 다시 (같은 글자 청크는 벡터 재사용)
        - 해시는 같고 metadata(권리 정보 등)만 바뀐 문서: 임베딩 없이 metadata만 갱신
        - desired에 없는 문서: 그 문서의 청크만 삭제. 다른 문서는 건드리지 않는다
        """
        db = self.docs_in_db()
        sigs = {}
        for md in get_all(self.col, ["metadatas"])["metadatas"]:
            sigs.setdefault(md["doc_id"], md.get("meta_sig", ""))
        out = {"added": [], "changed": [], "meta_updated": [], "removed": [], "unchanged": []}
        for d in db:
            if d not in desired:
                self.col.delete(where={"doc_id": d})
                out["removed"].append(d)
        for d, (path, extra) in desired.items():
            sha, sig = file_sha256(path), _sig(extra)
            if d not in db:
                self._index(d, path, extra)
                out["added"].append(d)
            elif db[d]["sha"] != sha:
                self._index(d, path, extra)
                out["changed"].append(d)
            elif sigs.get(d) != sig:
                got = self.col.get(where={"doc_id": d}, include=["metadatas"])
                self.col.update(ids=got["ids"], metadatas=[{**md, **_scalar(extra), "meta_sig": sig}
                                                           for md in got["metadatas"]])
                out["meta_updated"].append(d)
            else:
                out["unchanged"].append(d)
        return out

    def _index(self, doc_id: str, path: Path, extra: dict | None = None) -> None:
        parsed = parse_file(path)
        src = self.sources().get(doc_id, {}) if self.root is not None else {}
        url = src.get("url") or parsed.source_url
        collected = src.get("collected_at") or parsed.collected_at
        chunks = chunk_fixed(parsed.pages, self.size, self.overlap) if parsed.pages else []
        old = self.col.get(where={"doc_id": doc_id}, include=["documents", "embeddings"])
        old_emb = old.get("embeddings")
        reuse = dict(zip(old["documents"] or [], [] if old_emb is None else list(old_emb)))
        texts = [c.text for c in chunks]
        need = [t for t in dict.fromkeys(texts) if t not in reuse and t not in self.cache]
        vec_of = {**{t: self.cache[t] for t in texts if t in self.cache}, **reuse}
        if need:
            vec_of.update(zip(need, self.emb.embed_passages(need)))
        self.stats["embedded_chunks"] += len(need)
        self.stats["embedded_chars"] += sum(len(t) for t in need)
        self.stats["reused_chunks"] += len(texts) - len(need)
        self.col.delete(where={"doc_id": doc_id})               # 이 문서의 이전 청크만 지운다
        if not chunks:
            return
        sha = file_sha256(path)
        base = {"doc_id": doc_id, "doc_sha256": sha, "title": parsed.title, "source_type": parsed.source_type,
                "source_url": url or "", "collected_at": collected or ""}
        if extra:
            base.update(_scalar(extra))
            base["meta_sig"] = _sig(extra)
        step = self.client.get_max_batch_size()
        for s in range(0, len(chunks), step):
            part = chunks[s:s + step]
            self.col.add(
                ids=[f"{doc_id}#c{i:04d}" for i in range(s, s + len(part))],
                embeddings=np.asarray([vec_of[c.text] for c in part], dtype=np.float32),
                documents=[c.text for c in part],
                metadatas=[{**base, "chunk_no": i, "page_start": c.page_start, "page_end": c.page_end}
                           for i, c in enumerate(part, start=s)])

    # ── 파일 관리 ─────────────────────────────────────────────────────
    def add_files(self, files: list[str | Path], subdir: str = "", url: str = "", collected_at: str = "",
                  note: str = "", overwrite: bool = False) -> list[str]:
        ids = []
        for f in map(Path, files):
            if f.suffix.lower() not in SUPPORTED:
                raise SystemExit(f"지원하지 않는 형식: {f.name} (지원: {', '.join(SUPPORTED)})")
            dest = self.root / subdir / f.name
            if dest.exists() and not overwrite and file_sha256(dest) != file_sha256(f):
                raise SystemExit(f"{dest.relative_to(self.root)}에 내용이 다른 파일이 이미 있다 (바꾸려면 --overwrite)")
            dest.parent.mkdir(parents=True, exist_ok=True)
            if f.resolve() != dest.resolve():
                shutil.copy2(f, dest)
            doc_id = dest.relative_to(self.root).as_posix()
            if url or collected_at or note:
                self.set_source(doc_id, url, collected_at, note)
            ids.append(doc_id)
        return ids

    def remove(self, doc_ids: list[str], keep_file: bool = False) -> Path | None:
        """DB에서 지우고, 원본 파일은 data/external_removed/<시각>/로 옮긴다 (바로 지우지 않음)."""
        trash = None if keep_file else self.root.parent / "external_removed" / time.strftime("%Y%m%d-%H%M%S")
        s = self.sources()
        for d in doc_ids:
            self.col.delete(where={"doc_id": d})
            p = self.root / d
            if trash is not None and p.exists():
                (trash / d).parent.mkdir(parents=True, exist_ok=True)
                shutil.move(str(p), str(trash / d))
            s.pop(d, None)
        (self.root / SOURCES_FILE).write_text(json.dumps(s, ensure_ascii=False, indent=2), encoding="utf-8")
        return trash

    # ── 검색 ──────────────────────────────────────────────────────────
    def search(self, query: str | np.ndarray, k: int = 5, where: dict | None = None) -> list[Hit]:
        n = min(k, self.col.count())
        if n == 0:
            return []
        qv = self.emb.embed_queries([query])[0] if isinstance(query, str) else np.asarray(query, dtype=np.float32)
        r = self.col.query(query_embeddings=[qv], n_results=n, where=where,
                           include=["documents", "metadatas", "distances"])
        hits = []
        for rank, (cid, doc, md, dist) in enumerate(zip(r["ids"][0], r["documents"][0], r["metadatas"][0],
                                                        r["distances"][0]), start=1):
            meta = {k_: md[k_] for k_ in ("doc_id", "title", "source_type", "source_url")}
            hits.append(Hit(Chunk(cid, doc, md["page_start"], md["page_end"], meta), 1.0 - float(dist), rank))
        return hits
