"""학칙 구조 인식 청킹 (개선 실험 E2).

baseline(고정 800자)과 다른 점
1. 쪽 머리말 제거 + 줄 이어 붙이기: 줄 끝에 공백이 있으면 띄어 쓰고, 없으면 단어 중간 줄바꿈으로 보고 붙인다
   ("사범\n대학" → "사범대학")
2. 본문은 조(條) 단위 청크. 앞에 "[학칙 > 제8장 휴학… > 제26조(휴학)]" 같은 맥락 머리말을 붙인다
   - 개정·신설 날짜를 모아 머리말에 "개정이력: 1999.2.9" 형태로 넣는다 (개정 날짜 문항 대응)
   - 너무 긴 조는 항(①②…) 경계에서 나눈다
3. 부칙은 "부칙(1981.5.19 개정)" 블록 단위 (부칙에만 있는 경과조치 문항 대응)
4. 별표(p.39~)는 고정 길이로 자르되 "[학칙 별표]" 머리말을 붙인다
5. p.9 성적 표(등급 열 + 성적점 열로 따로 추출됨)를 "A+=4.3, Ao=4.0 …"으로 복원한다
"""
from __future__ import annotations

import re
import time

from . import config
from .corpus import Chunk, file_sha256

_HEADER_LINE_RE = re.compile(r"^\s*(?:이화여자대학교 학칙|\d+\s*-\s*\d+\s*-\s*\d+)\s*$")
_CHAPTER_RE = re.compile(r"^제\d+장\s")
_ARTICLE_RE = re.compile(r"^(제\d+조(?:의\d+)?)\s*(\(([^)]*)\))?")
_BUCHIK_RE = re.compile(r"^\s*부칙")
_BYEOLPYO_RE = re.compile(r"^\s*\[별표\s*\d")
_STRUCT_START_RE = re.compile(
    r"^\s*(제\d+장\s|제\d+조|[①-⑳]|ⓛ|\d+\.\s|\(\d+\)|부칙|\[(별표|본조|제목|전문|개정|신설|성적)|등급\s*$|성적점\s*$)"
)
_AMEND_RE = re.compile(r"(개정|신설|전문개정|제목개정|본조신설)\s*([\d.\s,]+\d)")
_PARA_RE = re.compile(r"(?=[①-⑳])")
_GRADE_RE = re.compile(r"^(A\+|Ao|A-|A|B\+|Bo|B-|B|C\+|Co|C-|C|D\+|Do|D-|D|F)\s*$")
_NUM_RE = re.compile(r"^\d(\.\d)?\s*$")

MAX_ARTICLE_CHARS = 1200


def _load_lines(pdf_path=config.EWHA_PDF) -> list[tuple[int, str]]:
    import pymupdf

    out = []
    with pymupdf.open(str(pdf_path)) as doc:
        for i, page in enumerate(doc):
            for ln in page.get_text().split("\n"):
                if ln.strip() and not _HEADER_LINE_RE.match(ln):
                    out.append((i + 1, ln))
    return out


def _restore_grade_tables(lines: list[tuple[int, str]]) -> list[tuple[int, str]]:
    """'등급','성적점', A+ … F, 4.3 … 0 처럼 열로 풀린 표를 한 줄로 복원 (개수가 맞을 때만)."""
    out, i = [], 0
    while i < len(lines):
        pg, ln = lines[i]
        if ln.strip().replace(" ", "") == "등급" and i + 1 < len(lines) and lines[i + 1][1].strip() == "성적점":
            j = i + 2
            grades = []
            while j < len(lines) and _GRADE_RE.match(lines[j][1].strip()):
                grades.append(lines[j][1].strip()); j += 1
            while j < len(lines) and re.fullmatch(r"[\s\ue000-\uf8ff]+", lines[j][1]):
                j += 1                                            # 표의 괄호 그림 문자(사설 영역) 줄 건너뛰기
            nums = []
            while j < len(lines) and _NUM_RE.match(lines[j][1].strip()):
                nums.append(lines[j][1].strip()); j += 1
            groups = list(dict.fromkeys(g[0] for g in grades))
            if grades and len(groups) == len(nums) < len(grades):
                # 1981 부칙 표: A+·A·A-가 괄호로 묶여 성적점 하나를 공유 → 글자 묶음별로 같은 값을 준다
                by_letter = dict(zip(groups, nums))
                nums = [by_letter[g[0]] for g in grades]
            if grades and len(grades) == len(nums):
                pairs = ", ".join(f"{g}={n}" for g, n in zip(grades, nums))
                table = f"[성적 등급표] 등급별 성적점: {pairs}"
                if j < len(lines) and re.match(r"^\s*\((개정|신설)", lines[j][1]):
                    table += " " + lines[j][1].strip(); j += 1
                # PDF 추출 순서상 표가 다음 조 중간에 끼므로, 표를 예고한 "다음과 같이" 줄 뒤로 옮긴다
                anchor = next((k for k in range(len(out) - 1, -1, -1) if "다음과 같이" in out[k][1]), None)
                if anchor is not None:
                    a = anchor
                    while a + 1 < len(out) and not _STRUCT_START_RE.match(out[a + 1][1]):
                        a += 1                                  # 그 문장이 끝나는 줄까지
                    out.insert(a + 1, (out[a][0], table))
                else:
                    out.append((pg, table))
                i = j
                continue
        out.append((pg, ln))
        i += 1
    return out


def _join_lines(lines: list[tuple[int, str]]) -> list[tuple[int, str]]:
    """논리적 줄(구조 단위)로 합친다. 반환: (시작 쪽, 텍스트)."""
    merged: list[list] = []
    for pg, ln in lines:
        if not merged or _STRUCT_START_RE.match(ln):
            merged.append([pg, ln.strip(), ln.endswith(" ")])
            continue
        prev = merged[-1]
        sep = " " if prev[2] else ""
        prev[1] = (prev[1] + sep + ln.strip()).strip()
        prev[2] = ln.endswith(" ")
    return [(pg, re.sub(r"\s{2,}", " ", t)) for pg, t, _ in merged]


def _amend_dates(text: str) -> list[str]:
    dates = []
    for _, blob in _AMEND_RE.findall(text):
        for d in re.split(r",\s*", blob):
            d = re.sub(r"\s+", "", d).rstrip(".")
            if re.match(r"^\d{4}\.\d{1,2}\.\d{1,2}$", d) and d not in dates:
                dates.append(d)
    return dates


def _split_long(text: str) -> list[str]:
    if len(text) <= MAX_ARTICLE_CHARS:
        return [text]
    parts, cur = [], ""
    for seg in _PARA_RE.split(text):
        if cur and len(cur) + len(seg) > MAX_ARTICLE_CHARS:
            parts.append(cur); cur = seg
        else:
            cur += seg
    if cur:
        parts.append(cur)
    return parts


def build_article_chunks(pdf_path=config.EWHA_PDF, byeolpyo_size: int = 800) -> list[Chunk]:
    logical = _join_lines(_restore_grade_tables(_load_lines(pdf_path)))

    # 구간 나누기: 본문 / 부칙 / 별표
    units: list[dict] = []          # {kind, title, chapter, pages, lines}
    chapter = ""
    section = "body"
    for pg, t in logical:
        if section != "byeolpyo" and _BYEOLPYO_RE.match(t):
            section = "byeolpyo"
            units.append({"kind": "byeolpyo", "title": t[:40], "chapter": "", "pages": [pg], "lines": [t]})
            continue
        if section == "byeolpyo":
            if _BYEOLPYO_RE.match(t):
                units.append({"kind": "byeolpyo", "title": t[:40], "chapter": "", "pages": [pg], "lines": [t]})
            else:
                units[-1]["lines"].append(t); units[-1]["pages"].append(pg)
            continue
        if _BUCHIK_RE.match(t):
            section = "buchik"
            units.append({"kind": "buchik", "title": t.strip(), "chapter": "부칙", "pages": [pg], "lines": [t.strip()]})
            continue
        if section == "body" and _CHAPTER_RE.match(t):
            chapter = t.strip()
            continue
        m = _ARTICLE_RE.match(t) if section == "body" else None
        if m:
            title = m.group(1) + (f"({m.group(3)})" if m.group(3) else "")
            units.append({"kind": "article", "title": title, "chapter": chapter, "pages": [pg], "lines": [t]})
            continue
        if not units:
            units.append({"kind": "preamble", "title": "학칙 머리", "chapter": "", "pages": [pg], "lines": [t]})
        else:
            units[-1]["lines"].append(t); units[-1]["pages"].append(pg)

    chunks: list[Chunk] = []

    def add(text, pages, meta):
        chunks.append(Chunk(f"a{len(chunks):04d}", text, min(pages), max(pages), meta))

    for u in units:
        body = "\n".join(u["lines"])
        if u["kind"] == "byeolpyo":
            for i in range(0, len(body), byeolpyo_size):
                add(f"[학칙 별표] {u['title']}\n{body[i:i + byeolpyo_size]}", u["pages"],
                    {"kind": "byeolpyo", "title": u["title"]})
            continue
        if u["kind"] == "article" and re.search(r"삭제\s*\(", body) and len(body) < 40:
            continue                                          # "제29조 삭제 (1987.9.1)" 같은 빈 조
        dates = _amend_dates(body)
        path = " > ".join(x for x in ("학칙", u["chapter"], u["title"]) if x)
        header = f"[{path}]" + (f" 개정이력: {', '.join(dates)}" if dates else "")
        for part in _split_long(body):
            add(f"{header}\n{part}", u["pages"],
                {"kind": u["kind"], "title": u["title"], "chapter": u["chapter"], "amend_dates": dates})
    return chunks


def build_article_index(name: str, embedder):
    from .index import VectorIndex, index_path

    chunks = build_article_chunks()
    vectors = embedder.embed_passages([c.text for c in chunks])
    meta = {
        "name": name, "source": "data/ewha.pdf", "source_sha256": file_sha256(config.EWHA_PDF),
        "chunker": {"type": "article", "max_article_chars": MAX_ARTICLE_CHARS, "byeolpyo_size": 800},
        "embedder": embedder.model_id, "n_chunks": len(chunks), "dim": int(vectors.shape[1]),
        "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    idx = VectorIndex(chunks, vectors, meta)
    idx.save(index_path(name))
    return idx
