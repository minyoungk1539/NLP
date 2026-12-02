"""위키백과 검색 (MMLU 지식형 문항의 배경지식용).

과제 규칙: 위키백과는 api.php로만 접근, 외부 소스 원문은 제출물에 업로드·링크.
→ 모든 API 응답을 data/wiki_cache/api/*.json에 원문 그대로 저장하고, 같은 요청은 캐시에서 읽는다.
LLM 호출은 쓰지 않는다 (검색어는 질문에서 규칙으로 뽑고, 순위는 임베딩으로 매긴다).

흐름
  1) 검색어: 질문 문장의 핵심어(불용어 제거) + 대문자 고유명사 묶음 + 짧은 선택지
  2) list=search 로 문서 제목 찾기 → prop=extracts(평문)로 본문 가져오기
  3) 본문을 문단 단위 청크(~800자)로 나눠 passage 임베딩 → 질문(query) 임베딩과 코사인 유사도 상위 k개
"""
from __future__ import annotations

import hashlib
import json
import re
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

import numpy as np

from . import config

API = "https://en.wikipedia.org/w/api.php"
UA = "NLP-course-RAG-project/0.1 (educational; python-urllib)"
CACHE = config.DATA_DIR / "wiki_cache"

_STOP = set("""
a an the of to in on for by with at from as is are was were be been being this that these those which what who whom whose
when where why how do does did done have has had having not no nor or and but if then than so such can could would should
will shall may might must following best most least likely statement statements describe describes described true false
correct incorrect except all any some each other one two three question questions answer according following refers
information passage text it its they them their there here into about between under over also only more much many very
following, i you he she we his her our your my me us him itself themselves following: following?
during says said way while asked see infer believed
""".split())

_lock = threading.Lock()
_next = [0.0]
MIN_INTERVAL_S = 3.0          # 위키백과 429를 받지 않도록 분당 20회 이하


def _key(obj) -> str:
    return hashlib.sha1(json.dumps(obj, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()[:20]


def api_get(params: dict) -> dict:
    """api.php GET (디스크 캐시 + 3초 간격 + 429면 Retry-After만큼 대기)."""
    params = {"format": "json", "formatversion": "2", **params}
    path = CACHE / "api" / f"{_key(params)}.json"
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))["response"]
    url = API + "?" + urllib.parse.urlencode(params)
    err = None
    for attempt in range(6):
        with _lock:                                  # 모든 스레드 합쳐 한 번에 하나씩, 간격 MIN_INTERVAL_S
            now = time.monotonic()
            if _next[0] > now:
                time.sleep(_next[0] - now)
            try:
                req = urllib.request.Request(url, headers={"User-Agent": UA})
                with urllib.request.urlopen(req, timeout=30) as r:
                    data = json.loads(r.read().decode("utf-8"))
                _next[0] = time.monotonic() + MIN_INTERVAL_S
                break
            except urllib.error.HTTPError as e:
                err = e
                if e.code not in (429, 500, 502, 503, 504):
                    _next[0] = time.monotonic() + MIN_INTERVAL_S
                    raise
                ra = e.headers.get("Retry-After", "")
                wait = max(int(ra) if ra.isdigit() else 0, 15 * (attempt + 1)) + 2      # 서버가 알려 준 대기 시간 준수
                _next[0] = time.monotonic() + wait
            except Exception as e:                   # 네트워크 오류
                err = e
                _next[0] = time.monotonic() + 10 * (attempt + 1)
    else:
        raise RuntimeError(f"wikipedia api failed: {err}")
    if "error" in data:                              # 오류 응답은 캐시에 남기지 않는다
        raise RuntimeError(f"wikipedia api error: {data['error']}")
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps({"url": url, "params": params, "fetched": time.strftime("%Y-%m-%d %H:%M:%S"),
                               "response": data}, ensure_ascii=False), encoding="utf-8")
    tmp.replace(path)
    return data


def search(query: str, limit: int = 3) -> list[str]:
    if not query.strip():
        return []
    data = api_get({"action": "query", "list": "search", "srsearch": query[:250], "srlimit": limit,
                    "srprop": "", "srnamespace": 0})
    return [h["title"] for h in data.get("query", {}).get("search", [])]


def extract(title: str, intro: bool = False, max_chars: int = 15000) -> str:
    params = {"action": "query", "prop": "extracts", "explaintext": 1, "redirects": 1, "titles": title}
    if intro:
        params["exintro"] = 1
    data = api_get(params)
    pages = data.get("query", {}).get("pages", [])
    text = pages[0].get("extract", "") if pages else ""
    return (text or "")[:max_chars]


# ── 검색어 만들기 ──
_CAP_RE = re.compile(r"\b([A-Z][a-zA-Z'’\-]+(?:\s+(?:of|de|von|van|the|[A-Z][a-zA-Z'’\-]+|[a-z]+(?=\s+[A-Z])))*)")


def _words(text: str) -> list[str]:
    return [w for w in re.findall(r"[A-Za-z][A-Za-z'’\-]+", text) if w.lower().strip("'’") not in _STOP and len(w) > 2]


def make_queries(stem: str, options: dict[str, str]) -> list[tuple[str, int, bool]]:
    """(검색어, 결과 수, 본문 전체 여부) 목록."""
    stem = re.sub(r"^\s*(QUESTION\s*\d+\)\s*)+", "", stem).strip()
    sents = re.split(r"(?<=[.?!:])\s+", stem)
    question = sents[-1] if len(stem) > 400 else stem                 # 긴 지문이면 마지막 문장(질문)
    kw = list(dict.fromkeys(_words(question)))
    queries = []
    if kw:
        queries.append((" ".join(kw[:10]), 3, True))
    ents = []
    for m in _CAP_RE.finditer(stem):
        e = m.group(1).strip()
        if e.split()[0].lower() in _STOP or len(e) < 4:
            continue
        ents.append(e)
    ents = list(dict.fromkeys(ents))[:4]
    if ents:
        queries.append((" ".join(ents), 2, True))
    for opt in options.values():
        o = opt.strip().strip('"').strip()
        w = _words(o)
        if 1 <= len(w) <= 4 and len(o) <= 60:
            queries.append((" ".join(w), 1, False))
    return queries


def _chunks(title: str, text: str, size: int = 800) -> list[str]:
    out, section, buf = [], "", ""
    for para in re.split(r"\n\s*\n|\n(?===)", text):
        para = para.strip()
        if not para:
            continue
        m = re.match(r"^=+\s*(.+?)\s*=+\s*(.*)$", para, re.S)
        if m:
            if buf:
                out.append((section, buf)); buf = ""
            section, para = m.group(1), m.group(2).strip()
            if section.lower() in ("see also", "references", "further reading", "external links", "notes", "sources",
                                   "bibliography", "citations"):
                break
            if not para:
                continue
        if len(buf) + len(para) > size and buf:
            out.append((section, buf)); buf = ""
        buf = (buf + "\n" + para).strip()
        while len(buf) > size * 1.6:
            out.append((section, buf[:size])); buf = buf[size:]
    if buf:
        out.append((section, buf))
    return [f"{title}" + (f" > {s}" if s else "") + f"\n{t}" for s, t in out]


class WikiRetriever:
    def __init__(self, embedder, top_k: int = 4, min_score: float = 0.0, max_pages: int = 8):
        self.embedder, self.top_k, self.min_score, self.max_pages = embedder, top_k, min_score, max_pages
        self._emb_lock = threading.Lock()

    def _embed_chunks(self, chunks: list[str]) -> np.ndarray:
        path = CACHE / "emb" / f"{_key(chunks)}.npy"
        if path.exists():
            return np.load(path)
        vecs = self.embedder.embed_passages(chunks)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(path.stem + ".tmp.npy")
        np.save(tmp, vecs)
        tmp.replace(path)
        return vecs

    def candidates(self, q) -> list[tuple[str, str]]:
        """(title, chunk) 후보 목록."""
        pages: dict[str, bool] = {}
        for query, limit, full in make_queries(q.stem, q.options):
            for t in search(query, limit):
                pages[t] = pages.get(t, False) or full
            if len(pages) >= self.max_pages * 2:
                break
        out = []
        for title, full in list(pages.items())[: self.max_pages * 2]:
            text = extract(title, intro=not full)
            if text:
                out += [(title, c) for c in _chunks(title, text)]
        return out

    def background(self, q) -> tuple[str | None, list[dict]]:
        cands = self.candidates(q)
        if not cands:
            return None, []
        vecs = self._embed_chunks([c for _, c in cands])
        qv = self.embedder.embed_queries([q.render()])[0]
        sims = vecs @ qv
        order, per_title = [], {}
        for i in np.argsort(-sims):                      # 한 문서가 독차지하지 않게 문서당 최대 2개
            if sims[i] < self.min_score or len(order) >= self.top_k:
                break
            t = cands[i][0]
            if per_title.get(t, 0) >= 2:
                continue
            per_title[t] = per_title.get(t, 0) + 1
            order.append(i)
        if not order:
            return None, []
        text = "\n\n".join(f"[W{r + 1}] {cands[i][1]}" for r, i in enumerate(order))
        info = [{"title": cands[i][0], "score": round(float(sims[i]), 4)} for i in order]
        return text, info


def wiki_passages(query: str, embedder, n_pages: int = 3, top_k: int = 3, per_title: int = 2) -> list[dict]:
    """LLM이 만든 검색 질의로 위키백과 문서 n_pages개 → 문단 청크 → 질의 임베딩 상위 top_k (문서당 최대 per_title)."""
    titles = search(query, n_pages)
    words = query.split()
    for n in (6, 3):                     # 긴 키워드 나열은 검색 결과가 0건일 때가 많아 앞 단어만으로 다시 찾는다
        if titles or len(words) <= n:
            continue
        titles = search(" ".join(words[:n]), n_pages)
    cands = []
    for t in titles:
        text = extract(t)
        if text:
            cands += [(t, c) for c in _chunks(t, text)]
    if not cands:
        return []
    r = WikiRetriever(embedder)
    vecs = r._embed_chunks([c for _, c in cands])
    qv = embedder.embed_queries([query])[0]
    sims = (vecs @ qv) / (np.linalg.norm(vecs, axis=1) * np.linalg.norm(qv)).clip(1e-12)
    out, cnt = [], {}
    for i in np.argsort(-sims):
        t = cands[i][0]
        if cnt.get(t, 0) >= per_title:
            continue
        cnt[t] = cnt.get(t, 0) + 1
        body = cands[i][1].split("\n", 1)[1] if "\n" in cands[i][1] else cands[i][1]
        out.append({"id": f"wiki-live:{t}#{i}", "title": f"Wikipedia: {cands[i][1].split(chr(10), 1)[0]}", "text": body,
                    "score": round(float(sims[i]), 4)})
        if len(out) >= top_k:
            break
    return out
