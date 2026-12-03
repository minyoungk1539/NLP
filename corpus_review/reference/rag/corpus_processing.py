"""인용 구간 제외 가공본. 원본(raw_sources/)은 그대로 두고, 인덱싱에 쓸 가공 텍스트만 따로 만든다.

- 제외 대상
  · 인용 틀(Quote·Blockquote 등) 중 출처가 공유저작물로 확인되지 않은 인용 (rights_rereview: class OTHER)
  · 틀 없이 본문에 들어간 긴 인용 (문단 안 따옴표 짝, 30단어 이상)
- 제외 구간은 " [quotation omitted] "로 바꾼다 (앞뒤 문맥 유지)
- 기록: corpus/processed/<source_id>_rev<판>.json (원본 해시·구간·사유·가공본 해시), 가공본 .txt
  같은 원본·같은 규칙이면 항상 같은 가공본이 나온다 (재현 가능)
"""
from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

from .corpus_manager import ROOT, now, rel, sha256_file

MARK = " [quotation omitted] "
RULES = "v1: 인용 틀 OTHER(출처 공유저작물 미확인) + 틀 없는 따옴표 인용 30단어 이상"


def extract_of(raw_path: Path) -> str:
    j = json.loads(raw_path.read_text(encoding="utf-8"))
    return next(p for p in j["response"]["query"]["pages"] if p.get("extract"))["extract"]


def locate(text: str, quote: str) -> tuple[int, int] | None:
    """인용 문장을 본문에서 찾는다 (구두점·따옴표 차이 허용, 단어 순서로)."""
    words = re.findall(r"\w+", quote)
    if len(words) < 3:
        return None
    for ws in (words, words[:15]):
        m = re.search(r"\W+".join(map(re.escape, ws)), text, re.I)
        if m:
            if ws is words:
                return m.start(), m.end()
            tail = re.search(r"\W+".join(map(re.escape, words[-12:])), text[m.start():], re.I)
            if tail and tail.end() <= len(quote) * 1.5 + 50:
                return m.start(), m.start() + tail.end()
    head = re.search(r"\W+".join(map(re.escape, words[:8])), text, re.I)   # 앞 8단어·뒤 8단어로 따로
    if head:
        tail = re.search(r"\W+".join(map(re.escape, words[-8:])), text[head.start():], re.I)
        if tail and tail.end() <= len(quote) * 1.6 + 80:
            return head.start(), head.start() + tail.end()
    return None


def inline_spans(text: str, min_words: int = 30) -> list[tuple[int, int]]:
    out, pos = [], 0
    for para in text.split("\n"):
        marks = [m.start() for m in re.finditer(r"[\"“”]", para)]
        if len(marks) % 2 == 0:
            for a, b in zip(marks[0::2], marks[1::2]):
                if len(para[a + 1:b].split()) >= min_words:
                    out.append((pos + a, pos + b + 1))
        pos += len(para) + 1
    return out


def build(base: Path, row: dict, template_quotes: list[str]) -> dict:
    """가공본을 만들고 기록을 돌려준다. 원본은 읽기만 한다."""
    raw = ROOT / row["raw_file_path"]
    text = extract_of(raw)
    spans, notes, missing = [], [], 0
    for q in template_quotes:
        loc = locate(text, q)
        if loc:
            spans.append((*loc, "template_quote"))
        else:
            missing += 1
    for a, b in inline_spans(text):
        spans.append((a, b, "inline_quote"))
    spans.sort()
    merged = []
    for a, b, k in spans:
        if merged and a <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(b, merged[-1][1]), merged[-1][2] + ("" if k in merged[-1][2] else "+" + k))
        else:
            merged.append((a, b, k))
    out, last = [], 0
    for a, b, k in merged:
        out.append(text[last:a])
        out.append(MARK)
        notes.append({"start": a, "end": b, "kind": k, "chars": b - a, "preview": " ".join(text[a:b].split())[:80]})
        last = b
    out.append(text[last:])
    processed = "".join(out)
    d = base / "processed"
    d.mkdir(parents=True, exist_ok=True)
    stem = f"{row['source_id']}_rev{row['version_revision']}"
    txt = d / f"{stem}.txt"
    txt.write_text(processed, encoding="utf-8")
    rec = {"source_id": row["source_id"], "version": row["version_revision"], "rules": RULES,
           "raw_file": row["raw_file_path"], "raw_sha256": sha256_file(raw), "processed_file": rel(txt),
           "processed_sha256": hashlib.sha256(processed.encode("utf-8")).hexdigest(),
           "excluded": notes, "excluded_chars": sum(n["chars"] for n in notes), "text_chars": len(text),
           "template_quotes_not_located": missing, "created_at": now()}
    (d / f"{stem}.json").write_text(json.dumps(rec, ensure_ascii=False, indent=1), encoding="utf-8")
    return rec


def processed_path(base: Path, row: dict) -> Path | None:
    """기록이 있고 원본 해시가 맞을 때만 가공본 경로 (원본이 바뀌면 쓰지 않음)."""
    stem = f"{row['source_id']}_rev{row['version_revision']}"
    js, txt = base / "processed" / f"{stem}.json", base / "processed" / f"{stem}.txt"
    if not (js.exists() and txt.exists()):
        return None
    rec = json.loads(js.read_text(encoding="utf-8"))
    if rec["raw_sha256"] != row["file_hash"] or rec["processed_sha256"] != sha256_file(txt):
        raise SystemExit(f"{row['source_id']}: 가공본 기록이 원본·가공본 해시와 맞지 않는다 → 다시 만들 것")
    return txt


# ── 교재 PDF 가공본 (문제·정답·참고문헌·색인·판권 면·그림 출처 줄 제외) ───────────────────────────
PDF_RULES = "pdf-v5: 본문 범위(첫 장~정답/색인 전) + 문제·정답·참고문헌·그림 출처 구간 제외(목차의 절 제목에서 재개) + 쪽 머리말·그림 출처 줄 제거"
QA_HEAD = re.compile(r"^(Review Questions|Critical Thinking Questions|Personal Application Questions|Multiple Choice|"
                     r"Questions|Exercise Set [AB]|Problem Set [AB]|Thought Provokers|Assessment Questions|"
                     r"Check Your Understanding|Knowledge Check|Check Your Knowledge|Discussion Questions|References|Bibliography|Endnotes|Figure Attributions|"
                     r"For Further Exploration|About the Authors?|Answer Key)$", re.I)
CITE_LIKE = re.compile(r"https?://|www\.|\baccessed\b|^[a-z;]")      # 출처 문단이 다음 블록으로 이어지는 줄
RESUME = re.compile(r"^(CHAPTER \d+|Chapter Outline|Introduction|Key Terms|Summary|\d{1,2}\.\s+[A-Z][A-Z ,:'’-]{4,})$")
DROP_LINE = re.compile(r"^(Access for free at openstax\.org|\d{1,4}|\d+\s*•.*|.*•\s*\d+|Chapter \d+ .{0,60}\d*)$|"
                       r"\(credit[^)]*\)|is under a CC|licensed under a? ?CC|used (by|with) permission|public domain\.?$", re.I)


def build_pdf(base: Path, row: dict) -> dict:
    import pymupdf
    raw = ROOT / row["raw_file_path"]
    doc = pymupdf.open(str(raw))
    pages = [p.get_text() for p in doc]
    lines = [(i, l.strip()) for i, p in enumerate(pages) for l in p.splitlines() if l.strip()]
    # 본문 시작: '1.1 …' 절 제목이 두 번째로 나오는 쪽(첫째는 목차)의 2쪽 앞, 없으면 첫 '숫자. 제목' 줄
    sec = [i for i, l in lines if re.match(r"^1\.1\s+\S", l)]
    if len(sec) >= 2:
        start_pg = max(sec[1] - 2, sec[0] + 1)
    else:
        first = [i for i, l in lines if re.match(r"^\d{1,2}\.\s+[A-Z][A-Z ,:'’-]{4,}$", l)]
        start_pg = first[0] if first else 0
    # 본문 끝: 책 후반의 'Answer Key' 또는 'Index' 제목 쪽
    tail = [i for i, l in lines if l in ("Answer Key", "Index") and i > len(pages) * 0.6]
    end_pg = min(tail) if tail else len(pages)
    toc = {l[:30] for i, l in lines if i < start_pg and re.match(r"^\d{1,2}\.\d{1,2}\s+\S", l)}   # 목차의 절 제목
    kept, excluded, skipping, kind = [], {}, False, ""
    def ex(k, n):
        excluded[k] = excluded.get(k, 0) + n
    prev = ""
    for i, l in lines:
        prev, l_prev = l, prev
        prev, l = l, l
        prev_line = l_prev
        if i < start_pg:
            ex("front_matter", len(l))
            continue
        if i >= end_pg:
            ex("back_matter(answer_key/index)", len(l))
            continue
        if QA_HEAD.match(l):
            skipping, kind = True, l
            ex(f"section:{l}", len(l))
            continue
        if skipping and not QA_HEAD.match(l) and (RESUME.match(l) or l[:30] in toc):
            skipping = False                                   # 새 장·절 시작 (문항 번호 뒤의 학습목표 번호는 제외)
        if skipping:
            ex(f"section:{kind}", len(l))
            continue
        if DROP_LINE.search(l):
            ex("credit/header line", len(l))
            continue
        kept.append(l)
    text = "\n".join(kept)
    d = base / "processed"
    d.mkdir(parents=True, exist_ok=True)
    stem = f"{row['source_id']}_rev{row['version_revision']}"
    txt = d / f"{stem}.txt"
    txt.write_text(text, encoding="utf-8")
    qa_kinds = {k: v for k, v in excluded.items() if k.startswith("section:")}
    rec = {"source_id": row["source_id"], "version": row["version_revision"], "rules": PDF_RULES,
           "raw_file": row["raw_file_path"], "raw_sha256": sha256_file(raw), "processed_file": rel(txt),
           "processed_sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(),
           "pages": len(pages), "body_pages": [start_pg + 1, end_pg], "excluded_chars_by_kind": excluded,
           "excluded_chars": sum(excluded.values()), "text_chars": sum(len(l) for _, l in lines),
           "kept_chars": len(text), "qa_sections_excluded": qa_kinds, "excluded": [], "template_quotes_not_located": 0,
           "created_at": now()}
    (d / f"{stem}.json").write_text(json.dumps(rec, ensure_ascii=False, indent=1), encoding="utf-8")
    return rec


# ── v6: 문서 구조 기반 전처리 (v5는 DB v2 재현용으로 그대로 둠) ──────────────────────────────
PDF_RULES_V6 = ("pdf-v6 (박스 안 그림 설명 유지, Source(s): 출처 문단 제외, 연습 구간 재개는 뒤 10줄에 문항이 없을 때만, 연습 구간은 다른 제목·긴 본문 블록에서 중단, 참고문헌은 장·목차에서만 중단): 본문 범위(대소문자 무시 + 뒤따르는 줄 모양으로 확인한 색인·정답 시작 전) + 장 끝 연습 구간"
                "(짧은 제목 줄이 Questions/Exercises/Problems 등으로 끝나고 바로 뒤에 번호 문항이 이어질 때만) + "
                "본문 박스(PDF 색칠 사각형 영역)는 내용으로 판정: 질문·지시만 있거나 '답은 다양' 박스만 제외, "
                "풀이·계산·개념 설명 박스는 유지 + 쪽 머리말·그림 출처 줄 제거")
QA_TAIL = re.compile(r"(?i)^(?!.*[.!?]$)(?:[A-Z0-9][^\n]{0,70}\s)?(questions|exercises|problems|problem set [a-z]|"
                     r"exercise set [a-z]|thought provokers|knowledge check|check your knowledge|check your understanding|"
                     r"multiple choice|answer key)$")
REF_HEAD = re.compile(r"(?i)^(references|bibliography|endnotes|figure attributions|for further exploration|about the authors?)$")
ITEM = re.compile(r"^(\d{1,3}\s?\.(\s|$)|[A-Z]{1,3}\s?\d{1,3}\s?\.(\s|$))")      # 번호 문항만 (글머리표·문자 목록은 아님)
INDEX_LINE = re.compile(r"^[^\n]{1,80}?,?\s\d{1,4}(\s?[,–-]\s?\d{1,4})*$")
RUNNING_HEAD = re.compile(r"^(\d{1,4}\s+\d{1,2}(\.\d{1,2})?\s+•\s.*|\d{1,2}(\.\d{1,2})?\s+•\s.*\s\d{1,4})$")
QWORD = re.compile(r"(?i)^(what|why|how|which|who|when|where|explain|describe|identify|discuss|consider|imagine|think|"
                   r"prepare|record|calculate|compute|determine|list|compare|evaluate|would|should|do you|have you|is it)\b")


def _heading_like(l: str, nxt: list[str]) -> bool:
    """짧은 제목 줄(대부분 단어가 대문자로 시작, 끝 문장부호 없음, 번호·선지 아님) + 바로 뒤가 긴 본문 줄."""
    if not (4 <= len(l) <= 70) or re.search(r"[.?!:;,]$", l) or ITEM.match(l) or re.match(r"^[A-Da-d]\.\s", l):
        return False
    ws = [w for w in l.split() if w[0].isalpha()]
    if len(ws) < 2 or sum(w[0].isupper() for w in ws) / len(ws) < 0.6:
        return False
    return bool(nxt) and len(nxt[0]) > 40 and not ITEM.match(nxt[0]) and not nxt[0].startswith("•")


def _boxes(page):
    rects = [dr["rect"] for dr in page.get_drawings() if dr.get("fill") and dr["rect"].width > 200 and dr["rect"].height > 30
             and min(dr["fill"]) > 0.6 and max(dr["fill"]) < 0.99]                 # 옅은 바탕색 상자 (흰색·진한 띠 제외)
    out = []
    for r in rects:
        if not any(o.contains(r) for o in out):
            out = [o for o in out if not r.contains(o)] + [r]
    return out


QASK = re.compile(r"(?i)^(\d{1,3}\s?\.\s*)?(what|why|how|which|who|when|where|explain|describe|identify|discuss|"
                  r"prepare|record|calculate|compute|determine|compare|evaluate|list the|journalize)\b")


def _classify_box(header: str, lines: list[str]) -> tuple[str, str]:
    body = [l for l in lines if l.strip()]
    content = [l for l in body if not re.match(r"(?i)^(figure|table)\s*\d", l) and "openstax.org/r/" not in l
               and "http" not in l and "(credit" not in l]
    text = " ".join(body)
    sol_idx = next((i for i, l in enumerate(body) if re.fullmatch(r"(?i)(solution|solutions|answer|answers)", l.strip())), None)
    if sol_idx is not None:
        sol = " ".join(body[sol_idx + 1:])
        if re.match(r"(?i)answers will vary", sol.strip()) or len(sol.split()) < 25:
            return "remove", "연습 박스: 해답이 '답은 다양' 또는 매우 짧음"
        if re.search(r"\d", sol) or len(sol.split()) >= 60:
            return "keep", "풀이 예제: 해답에 계산·설명이 있음"
        return "remove", "연습 박스: 질문+짧은 해답"
    if not content:
        return "keep", "그림·링크 박스 (지식 문장 거의 없음, 유지)"
    qs = sum(1 for l in content if l.rstrip().endswith("?") or QASK.match(l))
    if qs >= 2 and qs >= len(content) * 0.4 and len(text.split()) < 250:
        return "remove", f"연습 박스: 질문·과제 지시 위주 ({qs}/{len(content)}줄), 해답 없음"
    return "keep", "설명 박스"


def build_pdf_v6(out_dir: Path, row: dict) -> dict:
    """원본은 읽기만. 가공본·기록은 out_dir에만 쓴다 (기존 processed/는 건드리지 않음)."""
    import pymupdf
    raw = ROOT / row["raw_file_path"]
    doc = pymupdf.open(str(raw))
    # 1) 쪽별 블록을 읽는 순서대로 줄로 펴고, 상자 영역에 속한 줄에 상자 번호를 붙인다
    lines, box_text, box_head, bid, blockinfo = [], {}, {}, 0, []
    for pno, page in enumerate(doc):
        rects = _boxes(page)
        blocks = sorted(page.get_text("blocks"), key=lambda b: (round(b[1]), b[0]))
        local = {}
        for r in rects:
            bid += 1
            local[bid] = r
        for b in blocks:
            if b[6] != 0:
                continue
            br = pymupdf.Rect(b[:4])
            inside = next((k for k, r in local.items() if r.contains(br) or (br & r).get_area() > 0.6 * br.get_area()), None)
            above = next((k for k, r in local.items() if 0 <= r.y0 - br.y1 <= 30 and br.x0 >= r.x0 - 5
                          and re.fullmatch(r"[A-Z0-9 :&'’,-]{4,60}", " ".join(b[4].split()))), None)
            blen = len(" ".join(b[4].split()))
            first_line = True
            for l in b[4].splitlines():
                if l.strip():
                    k = inside or above
                    lines.append((pno, l.strip(), k))
                    blockinfo.append((first_line, blen))
                    first_line = False
                    if inside:
                        box_text.setdefault(k, []).append(l.strip())
                    elif above:
                        box_head[k] = l.strip()
    n = len(doc)
    # 2) 본문 시작: v5와 같은 규칙 (목차 다음 '1.1' 절)
    sec = [i for i, l, _ in lines if re.match(r"^1\.1\s+\S", l)]
    if len(sec) >= 2:
        start_pg = max(sec[1] - 2, sec[0] + 1)
    else:
        first = [i for i, l, _ in lines if re.match(r"^\d{1,2}\.\s+[A-Z][A-Z ,:'’-]{4,}$", l)]
        start_pg = first[0] if first else 0
    # 3) 본문 끝: 후반부의 'index'/'answer key' 제목(대소문자 무시) + 뒤따르는 줄 모양 확인
    end_pg, end_reason = n, "없음"
    for k, (i, l, _) in enumerate(lines):
        if i > n * 0.6 and re.fullmatch(r"(?i)index|answer key", l):
            nxt = [x for _, x, _ in lines[k + 1:k + 41]]
            idx_like = sum(1 for x in nxt if INDEX_LINE.match(x) or re.fullmatch(r"[A-Z]", x))
            ans_like = sum(1 for x in nxt if re.match(r"(?i)^(chapter \d+|\d+\s?\.\s?[A-J]\b)", x))
            if (l.lower() == "index" and idx_like >= len(nxt) * 0.4) or (l.lower() == "answer key" and ans_like >= 3):
                end_pg, end_reason = i, f"'{l}' p.{i + 1} (뒤 40줄 중 색인형 {idx_like}, 정답형 {ans_like})"
                break
    toc = {l[:30] for i, l, _ in lines if i < start_pg and re.match(r"^\d{1,2}\.\d{1,2}\s+\S", l)}
    # 4) 상자 판정
    box_dec = {k: _classify_box(box_head.get(k, ""), v) for k, v in box_text.items()}
    kept, excluded, report = [], {}, {"sections": [], "boxes": [], "end": end_reason}

    def ex(kind, n_):
        excluded[kind] = excluded.get(kind, 0) + n_
    skipping, kind, cur, caption_box, kind_is_qa, citing = False, "", None, None, False, False
    for k, (i, l, box) in enumerate(lines):
        if i < start_pg:
            ex("front_matter", len(l))
            continue
        if i >= end_pg:
            ex("back_matter(index/answer_key)", len(l))
            continue
        if box is not None and box_dec.get(box, ("keep",))[0] == "remove":
            if re.match(r"(?i)^(figure|table)\s*\d", l):              # 지우는 연습 박스 안이라도 그림·표 설명문은 남긴다
                caption_box = box
            if caption_box == box and not (l.rstrip().endswith("?") or QASK.match(l) or l.startswith("•")):
                if not DROP_LINE.search(l):
                    kept.append(l)
                if "(credit" in l or l.rstrip().endswith(")"):
                    caption_box = None
                continue
            ex("exercise_box", len(l))
            continue
        if RUNNING_HEAD.match(l):                                   # 쪽 머리말 (쪽번호 장번호 • 절 제목 / 절 • 제목 쪽번호)
            ex("credit/header line", len(l))
            continue
        nxt = [x for _, x, _ in lines[k + 1:k + 7] if not RUNNING_HEAD.match(x)]
        bullet_q = sum(1 for x in nxt if x.startswith("•") and (x.rstrip().endswith("?") or QASK.match(x[1:].strip())))
        is_qa_head = bool(QA_TAIL.match(l)) and (any(ITEM.match(x) for x in nxt) or bullet_q >= 2)
        if is_qa_head or REF_HEAD.match(l):
            skipping, kind, kind_is_qa = True, l, bool(is_qa_head)
            cur = {"heading": l, "page": i + 1, "chars": 0, "first": "", "lines": []}
            report["sections"].append(cur)
            ex("section", len(l))
            continue
        first_line, blen = blockinfo[k]
        if re.match(r"^Sources?\s*:", l):                          # 사례·표 뒤 출처 문단 (인용 목록)
            citing = True
        elif citing and first_line and not CITE_LIKE.search(l):
            citing = False
        if citing:
            ex("citation_paragraph", len(l))
            continue
        hard_stop = RESUME.match(l) or re.match(r"(?i)^(figure\s\d+\.1\b|appendix\b)", l)
        prose_block = (first_line and blen > 250 and not ITEM.match(l) and not re.match(r"^[A-Da-d]\.\s", l)
                       and not QASK.match(l) and not l.startswith("•"))
        ahead = []                                                 # 다음 연습 제목 전까지의 뒤 10줄
        for _, x, _ in lines[k + 1:k + 11]:
            if QA_TAIL.match(x):
                break
            ahead.append(x)
        exercise_ahead = any(ITEM.match(x) or re.match(r"^([A-Za-z]|[ivx]{1,4})\.\s", x) or x.rstrip().endswith("?")
                             for x in ahead)
        soft_stop = (not re.match(r"^([A-Za-z]|[ivx]{1,4})\.\s", l) and (_heading_like(l, nxt) or prose_block)
                     and not exercise_ahead)
        items_ahead = sum(1 for x in ahead if ITEM.match(x))
        toc_stop = l[:30] in toc and not (kind_is_qa and items_ahead >= 2)  # 절 제목 뒤에 문항이 2개 이상 이어지면 절별 복습 문항 묶음
        if skipping and not QA_TAIL.match(l) and (hard_stop or toc_stop or (kind_is_qa and soft_stop)):
            skipping = False                                       # 연습 구간: 다른 제목·긴 본문 문단에서 멈춤 / 참고문헌: 장·목차에서만
        if skipping:
            ex("section", len(l))
            cur["chars"] += len(l)
            cur["lines"].append(l)
            if len(cur["first"]) < 120:
                cur["first"] += " " + l
            continue
        if DROP_LINE.search(l):
            ex("credit/header line", len(l))
            continue
        kept.append(l)
    for k, (dec, why) in box_dec.items():
        report["boxes"].append({"box": k, "header": box_head.get(k, ""), "decision": dec, "reason": why,
                                "chars": sum(len(x) for x in box_text[k]), "first": " ".join(box_text[k])[:120]})
    text = "\n".join(kept)
    # 5) 남은 색인형 줄 묶음 검사 (8줄 이상 연속)
    run, worst = 0, 0
    for l in kept:
        run = run + 1 if INDEX_LINE.match(l) else 0
        worst = max(worst, run)
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = f"{row['source_id']}_rev{row['version_revision']}"
    (out_dir / f"{stem}.txt").write_text(text, encoding="utf-8")
    rec = {"source_id": row["source_id"], "version": row["version_revision"], "rules": PDF_RULES_V6,
           "raw_file": row["raw_file_path"], "raw_sha256": sha256_file(raw), "processed_file": rel(out_dir / f"{stem}.txt"),
           "processed_sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(), "pages": n,
           "body_pages": [start_pg + 1, end_pg], "excluded_chars_by_kind": excluded, "kept_chars": len(text),
           "text_chars": sum(len(l) for _, l, _ in lines), "max_index_like_run_left": worst, "report": report,
           "excluded": [], "template_quotes_not_located": 0, "created_at": now()}
    (out_dir / f"{stem}.json").write_text(json.dumps(rec, ensure_ascii=False, indent=1), encoding="utf-8")
    return rec


# ── 저작자 표시용 변경 내역 (가공본 기록 json에서 자료별로 생성) ────────────────────────────────
_REF_KIND = re.compile(r"(?i)^(references|bibliography|endnotes|for further exploration)$")
_ABOUT = re.compile(r"(?i)^about the authors?$")
_FIG_ATTR = re.compile(r"(?i)^figure attributions$")
_IMG_CIT = re.compile(r"(?i)^image (citations|credits)")
_SOLN = re.compile(r"(?i)^(\w\s+)?(solutions?|answers?)\b")


def change_summary(base: Path, row: dict) -> str:
    """ATTRIBUTION.md의 '변경:' 문장. 실제 가공 기록(corpus/processed/<id>_rev<판>.json)에 적힌 것만 쓴다."""
    stem = f"{row['source_id']}_rev{row['version_revision']}"
    js = base / "processed" / f"{stem}.json"
    tail = "→ 800자 청크(150자 겹침) → solar-embedding-2 임베딩. 원본 파일은 수정하지 않음"
    if not js.exists():
        return f"텍스트 추출만 함(내용 삭제 없음) {tail}."
    rec = json.loads(js.read_text(encoding="utf-8"))
    rec_rel = f"corpus/processed/{stem}.json"
    if "report" not in rec:                                     # 위키 인용 제외 가공본
        ex = rec.get("excluded", [])
        if not ex:
            return (f"제3자 인용문 검사(가공 규칙 {rec.get('rules', '').split(':', 1)[0]}) 결과 대체할 인용 구간 없음 — "
                    f"내용 삭제 없음 {tail}. 검사 기록: {rec_rel}.")
        tq = sum(1 for e in ex if "template_quote" in e["kind"])
        iq = sum(1 for e in ex if e["kind"] == "inline_quote")
        chars = sum(int(e["chars"]) for e in ex)
        return (f"제3자 인용문 {len(ex)}곳({chars:,}자; 인용 틀 {tq}·틀 없는 30단어 이상 따옴표 인용 {iq})을 "
                f"'[quotation omitted]'로 대체 {tail}. 대체 위치 기록: {rec_rel}.")
    rep, exk = rec["report"], rec.get("excluded_chars_by_kind", {})
    qa, refs, about, figattr, imgcit, soln = [], [], 0, 0, 0, 0
    for s in rep.get("sections", []):
        if s.get("kind") == "front":
            continue
        h = s["heading"].strip()
        if _REF_KIND.match(h):
            refs.append(h)
        elif _ABOUT.match(h):
            about += 1
        elif _FIG_ATTR.match(h):
            figattr += 1
        elif _IMG_CIT.match(h):
            imgcit += 1
        elif _SOLN.match(h):
            soln += 1
        else:
            qa.append(h)
    parts = []
    rules = rec.get("rules", "").split(" ", 1)[0].split(":", 1)[0]
    bp = rec.get("body_pages") or [1, rec.get("pages")]
    if exk.get("front_matter"):
        parts.append(f"본문 앞부분(표지·판권·목차 등, p.1–{bp[0] - 1}) 제외" if rec.get("body_pages")
                     else "본문 앞 제목 면·공지·저자 소개·감사의 글 제외" if rules.startswith("pressbooks-")
                     else "본문 앞 표지·판권·목차 제외")
    if exk.get("back_matter(index/answer_key)") and rec.get("body_pages"):
        parts.append(f"본문 뒤 색인·정답(p.{bp[1] + 1}–{rec.get('pages')}) 제외")
    if qa:
        real = {s["heading"].strip() for s in rep.get("sections", []) if s.get("chars", 1) > 0}
        top = sorted({h for h in qa if h in real and not re.match(r"^[a-z0-9]{1,3}[.)]\s", h)},
                     key=lambda h: (-qa.count(h), h))[:4]
        parts.append(f"장·절 끝 연습·복습 문항 구간 {len(qa)}곳 제외(예: {', '.join(top)})")
    nbox = sum(1 for b in rep.get("boxes", []) if b.get("decision") == "remove")
    if nbox:
        parts.append(f"본문 안 연습 상자 {nbox}개 제외(질문·지시만 있는 상자; 풀이·설명 상자와 그림·표 설명은 유지)")
    nex = sum(1 for b in rep.get("boxes", []) if b.get("kind") == "exercise_box")
    if nex:
        parts.append(f"퀴즈·과제·연습 사례 상자 {nex}개 제외")
    ntoc = len(rec.get("toc_blocks", [])) + sum(1 for b in rep.get("boxes", []) if b.get("kind") == "table_of_contents")
    if ntoc:
        parts.append(f"목차 {ntoc}곳 제외")
    if soln:
        parts.append(f"연습문제 해답 {soln}곳 제외")
    if refs:
        parts.append(f"참고문헌·미주 {len(refs)}곳 제외")
    if imgcit:
        parts.append(f"이미지 출처 목록 {imgcit}곳 제외")
    if exk.get("third_party_permission_table"):
        n_perm = len(rep.get("permission_blocks", []))
        parts.append(f"제3자 저작권·허락 표기가 있는 표·캡션 {n_perm}개 제외")
    if about:
        parts.append(f"저자 소개 {about}곳 제외")
    if figattr:
        parts.append(f"그림 출처 목록 {figattr}곳 제외")
    if rep.get("h5p_removed"):
        parts.append(f"H5P 대화형 퀴즈 {rep['h5p_removed']}개 제거")
    if exk.get("question_paragraph"):
        parts.append(f"질문만으로 된 문단 {rep.get('question_paragraphs', 0)}개 제외")
    if exk.get("citation_paragraph"):
        parts.append("사례·표 뒤 'Source(s):' 출처 문단 제외")
    if exk.get("credit/header line"):
        parts.append("구분선·쪽 번호 줄 제거" if rules.startswith("text-") else "쪽 머리말·쪽 번호·그림 출처(credit) 줄 제거")
    rules = rec.get("rules", "").split(" ", 1)[0].split(":", 1)[0]
    src = ("공식 텍스트 내보내기본에서" if rules.startswith("text-") else
           "Pressbooks 공개 API 본문(HTML)에서" if rules.startswith("pressbooks-") else "PDF에서 텍스트 추출 후")
    sel = rep.get("selection")
    if sel:
        src = (f"[수록 범위] 제3자 저작물(조문 원문·제3자 인용·허락 자료)이 든 장은 원본에서도 제외하고 "
               f"본문 {sel['kept_body_items']}/{sel['total_body_items']}개 항목만 수록(제외 목록은 원본 파일 머리말). " + src)
    return (f"{src} {'; '.join(parts) or '삭제 없음'} (가공 규칙 {rules}, "
            f"원문 {rec.get('text_chars', 0):,}자 중 {rec.get('kept_chars', 0):,}자 사용) {tail}. "
            f"제외 구간 기록: {rec_rel}.")


# ── 2026-11-24 전문 자료 확장용 가공 (기존 v5·v6 결과는 바꾸지 않음) ─────────────────────────────
_PERM = re.compile(r"(?i)copyright|used (by|with) permission|reprinted (by|with) permission|reproduced (by|with) permission")
_OPEN_LIC = re.compile(r"(?i)CC BY|creative commons|openstax|copyright,? rice\b|\(attribution: copyright\s*$|public domain|CC0")
_CAPTION = re.compile(r"^(TABLE|Table|FIGURE|Figure)\s+\d+\.\d+\b")


def drop_permission_tables(text: str) -> tuple[str, list[dict]]:
    """캡션에 제3자 저작권·허락 표기가 있는(CC·OpenStax·공공 영역 아님) 표·그림: 캡션을 지우고, 표면 캡션 앞의 표 본문
    (마지막 문장 끝 줄 다음부터, 최대 150줄)도 지운다. 그림은 이미지를 인덱싱하지 않으므로 캡션만."""
    lines = text.split("\n")
    drop, rec = set(), []
    for i, l in enumerate(lines):
        if _CAPTION.match(l) and _PERM.search(l) and not _OPEN_LIC.search(l):
            j = i
            if l.upper().startswith("TABLE"):
                while j > 0 and i - j < 150 and not re.search(r"[.!?:]$", lines[j - 1].strip()):
                    j -= 1
            drop.update(range(j, i + 1))
            rec.append({"caption": l[:120], "lines": i - j + 1, "chars": sum(len(x) for x in lines[j:i + 1])})
    return "\n".join(x for k, x in enumerate(lines) if k not in drop), rec


def _finish(out_dir: Path, row: dict, raw: Path, text: str, rules: str, extra: dict) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = f"{row['source_id']}_rev{row['version_revision']}"
    (out_dir / f"{stem}.txt").write_text(text, encoding="utf-8")
    rec = {"source_id": row["source_id"], "version": row["version_revision"], "rules": rules,
           "raw_file": row["raw_file_path"], "raw_sha256": sha256_file(raw), "processed_file": rel(out_dir / f"{stem}.txt"),
           "processed_sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(), "kept_chars": len(text),
           "excluded": [], "template_quotes_not_located": 0, "created_at": now(), **extra}
    (out_dir / f"{stem}.json").write_text(json.dumps(rec, ensure_ascii=False, indent=1), encoding="utf-8")
    return rec


PDF_RULES_V6P = "pdf-v6p: pdf-v6 + 캡션에 제3자 저작권·허락 표기가 있는 표(캡션 앞 표 본문 포함)·그림 캡션 제외"


def build_pdf_v6p(out_dir: Path, row: dict) -> dict:
    rec = build_pdf_v6(out_dir, row)
    p = ROOT / rec["processed_file"]
    text, perm = drop_permission_tables(p.read_text(encoding="utf-8"))
    exk = dict(rec["excluded_chars_by_kind"])
    if perm:
        exk["third_party_permission_table"] = sum(x["chars"] for x in perm)
    rec["report"]["permission_blocks"] = perm
    keep = {k: rec[k] for k in ("pages", "body_pages", "text_chars", "max_index_like_run_left", "report")}
    return _finish(out_dir, row, ROOT / row["raw_file_path"], text, PDF_RULES_V6P,
                   {**keep, "excluded_chars_by_kind": exk})


OUTLINE_EXCL = re.compile(r"(?i)^(\w\s+)?(practice\s+)?(exercises?|problems?|questions?|solutions?.*|answers?.*|answer key|index|"
                          r"references|bibliography|further reading)$")
PDF_OUTLINE_RULES = ("pdf-outline-v1: PDF 책갈피(목차) 기준 — 첫 책갈피 앞(표지·판권·서문) 제외, 제목이 연습·문제·해답·정답·색인·"
                     "참고문헌인 책갈피 구간 제외, 여러 쪽에 반복되는 머리말·쪽 번호 줄 제거")


def build_pdf_outline_v1(out_dir: Path, row: dict) -> dict:
    import pymupdf
    raw = ROOT / row["raw_file_path"]
    doc = pymupdf.open(str(raw))
    toc = doc.get_toc()
    if not toc:
        raise SystemExit(f"{row['source_id']}: PDF 책갈피가 없어 pdf-outline-v1을 쓸 수 없다")
    lines = [(p, l.strip()) for p in range(len(doc)) for l in doc[p].get_text().splitlines() if l.strip()]
    from collections import Counter
    freq = Counter(l for _, l in lines)
    npg = len(doc)
    repeated = {l for l, c in freq.items() if c >= max(5, npg // 5) and len(l) < 80}
    norm = lambda s: re.sub(r"[^a-z]", "", s.lower())
    starts, pos = [], 0
    for lvl, title, page in toc:
        pg = max(page - 1, 0)
        idx = next((k for k in range(pos, len(lines)) if lines[k][0] == pg and norm(title) and
                    (norm(lines[k][1]) == norm(title) or norm(lines[k][1]).endswith(norm(title)))), None)
        if idx is None:
            idx = next((k for k in range(pos, len(lines)) if lines[k][0] >= pg), len(lines))
        starts.append((idx, title))
        pos = idx
    kept, exk, sections = [], {}, []
    first = starts[0][0]
    exk["front_matter"] = sum(len(l) for _, l in lines[:first])
    for n, (s, title) in enumerate(starts):
        e = starts[n + 1][0] if n + 1 < len(starts) else len(lines)
        seg = [l for _, l in lines[s:e]]
        if OUTLINE_EXCL.match(title.strip()):
            exk["section"] = exk.get("section", 0) + sum(len(l) for l in seg)
            sections.append({"heading": title, "page": lines[s][0] + 1 if s < len(lines) else npg, "chars": sum(len(l) for l in seg)})
            continue
        for l in seg:
            if l in repeated or re.fullmatch(r"\d{1,4}", l):
                exk["credit/header line"] = exk.get("credit/header line", 0) + len(l)
            else:
                kept.append(l)
    text = "\n".join(kept)
    return _finish(out_dir, row, raw, text, PDF_OUTLINE_RULES,
                   {"pages": npg, "body_pages": [lines[first][0] + 1, npg], "text_chars": sum(len(l) for _, l in lines),
                    "excluded_chars_by_kind": exk, "report": {"sections": sections, "boxes": [], "end": "없음"}})


TEXT_DROP_HEAD = re.compile(r"(?i)^(image (citations|credits)\b.*|works cited|bibliography|references|sources|further reading|"
                            r"(review|discussion|study) questions)\s*:?\s*$")
TEXT_RESUME = re.compile(r"(?i)^chapter\s+\d+\b|^(introduction|conclusion|appendix\b.*)$")
TEXT_RULES = ("text-v1: 공식 텍스트 내보내기본 — 목차·표지 면 제외(목차 뒤 첫 본문 문단 앞 제목부터 본문), 이미지 출처·참고문헌·"
              "복습 문항 제목부터 다음 장 제목(또는 200자 넘는 본문 문단) 전까지 제외, 구분선·쪽 번호 줄 제거")


def build_text_v1(out_dir: Path, row: dict) -> dict:
    raw = ROOT / row["raw_file_path"]
    L = [l.rstrip() for l in raw.read_text(encoding="utf-8-sig").splitlines()]
    toc = next((i for i, l in enumerate(L[:300]) if l.strip().lower() == "table of contents"), None)
    start = 0
    if toc is not None:
        prose = next(i for i in range(toc, len(L)) if len(L[i].strip()) > 200)
        start = max(i for i in range(toc, prose) if L[i].strip() and len(L[i].strip()) < 120 and "\t" not in L[i]
                    and not re.fullmatch(r"[_\s\d]+", L[i]))
    exk = {"front_matter": sum(len(l) for l in L[:start])}
    kept, skipping, sections, cur = [], False, [], None
    for l in L[start:]:
        s = l.strip()
        if TEXT_DROP_HEAD.match(s):
            skipping, cur = True, {"heading": s, "chars": 0}
            sections.append(cur)
            exk["section"] = exk.get("section", 0) + len(s)
            continue
        if skipping and (TEXT_RESUME.match(s) or len(s) > 200):   # 다음 장 제목 또는 본문 문단에서 재개
            skipping = False
        if skipping:
            cur["chars"] += len(s)
            exk["section"] = exk.get("section", 0) + len(s)
            continue
        if not s or re.fullmatch(r"[_\-\s\d]+", s):
            exk["credit/header line"] = exk.get("credit/header line", 0) + len(s)
            continue
        kept.append(s)
    text = "\n".join(kept)
    return _finish(out_dir, row, raw, text, TEXT_RULES,
                   {"pages": None, "body_pages": None, "text_chars": sum(len(l) for l in L),
                    "excluded_chars_by_kind": exk, "report": {"sections": sections, "boxes": [], "end": "없음"}})


PRESSBOOKS_RULES = ("pressbooks-html-v1: Pressbooks 공개 API 본문(HTML) — 앞부분(제목 면·공지·저자 소개·감사의 글) 제외, H5P 대화형 퀴즈 제거, "
                    "질문만으로 된 문단(노트·토론 질문) 제외, HTML 태그 제거")
_ITEM = re.compile(r"<!-- ITEM \| type=(?P<type>[\w-]+) \| id=(?P<id>\d+) \| title=(?P<title>.*?) \| link=(?P<link>\S+) \| modified=(?P<mod>\S*) -->")


def _html_text(h: str) -> str:
    import html as _h
    h = re.sub(r"(?is)<(script|style|iframe)\b.*?</\1>", " ", h)
    h = re.sub(r"(?is)<div[^>]*class=\"[^\"]*h5p[^\"]*\"[^>]*>\s*</div>", " ", h)
    h = re.sub(r"(?i)</?(p|div|h[1-6]|li|blockquote|tr|br|section|table|ul|ol)\b[^>]*>", "\n", h)
    t = _h.unescape(re.sub(r"<[^>]+>", " ", h))
    return "\n".join(re.sub(r"[ \t ]+", " ", l).strip() for l in t.splitlines() if l.strip())


def build_pressbooks_html_v1(out_dir: Path, row: dict, _pre=None, _rules: str | None = None) -> dict:
    raw = ROOT / row["raw_file_path"]
    s = raw.read_text(encoding="utf-8")
    pre_report = None
    if _pre is not None:                         # pressbooks-html-v2: HTML 단계에서 연습 상자·장 목차를 먼저 뺀다
        s, pre_report = _pre(s)
    parts = list(_ITEM.finditer(s))
    sel = json.loads(re.search(r"<!-- SELECTION (\{.*?\}) -->", s).group(1))
    kept, exk, sections, n_h5p, n_q = [], {}, [], 0, 0
    for k, m in enumerate(parts):
        body = s[m.end(): parts[k + 1].start() if k + 1 < len(parts) else len(s)]
        n_h5p += len(re.findall(r"(?i)class=\"h5p-iframe", body))
        text = _html_text(body)
        if m["type"] == "front-matter":
            exk["front_matter"] = exk.get("front_matter", 0) + len(text)
            sections.append({"heading": m["title"], "chars": len(text), "kind": "front"})
            continue
        lines = [m["title"]]
        for l in text.splitlines():
            core = re.sub(r"^(Note|Question)s?\s*\d*\s*[.:]\s*", "", l)
            sents = [x for x in re.split(r"(?<=[.?!])\s+", core) if x.strip()]
            if sents and all(x.rstrip("”\"’)").endswith("?") for x in sents) and len(l) < 1500:
                n_q += 1
                exk["question_paragraph"] = exk.get("question_paragraph", 0) + len(l)
                continue
            lines.append(l)
        kept.append("\n".join(lines))
    text = "\n\n".join(kept)
    boxes = []
    if pre_report is not None:
        boxes = pre_report
        for b in pre_report:
            exk[b["kind"]] = exk.get(b["kind"], 0) + b["chars"]
    return _finish(out_dir, row, raw, text, _rules or PRESSBOOKS_RULES,
                   {"pages": None, "body_pages": None, "text_chars": len(_html_text(raw.read_text(encoding="utf-8"))), "excluded_chars_by_kind": exk,
                    "report": {"sections": sections, "boxes": boxes, "end": "없음", "h5p_removed": n_h5p,
                               "question_paragraphs": n_q, "selection": sel}})


OUTLINE_EXCL_V2 = re.compile(r"(?i)^(.*\b(exercises?|problems?|questions?|solutions?|answers?|self-check|quiz(zes)?)|chapter \d+ solutions.*|"
                             r"index|references|bibliography|further reading|answer key|notes)\s*$")
PDF_OUTLINE_RULES_V2 = ("pdf-outline-v2: pdf-outline-v1과 같되, 제외할 책갈피 제목을 '끝이 연습·문제·질문·해답·정답·자가점검·퀴즈인 제목'과 "
                        "미주(Notes)·색인·참고문헌으로 넓힘")


def build_pdf_outline_v2(out_dir: Path, row: dict) -> dict:
    global OUTLINE_EXCL
    keep = OUTLINE_EXCL
    try:
        OUTLINE_EXCL = OUTLINE_EXCL_V2
        rec = build_pdf_outline_v1(out_dir, row)
    finally:
        OUTLINE_EXCL = keep
    p = ROOT / rec["processed_file"]
    text, perm = drop_permission_tables(p.read_text(encoding="utf-8"))
    exk = dict(rec["excluded_chars_by_kind"])
    if perm:
        exk["third_party_permission_table"] = sum(x["chars"] for x in perm)
    rec["report"]["permission_blocks"] = perm
    keep_f = {k: rec[k] for k in ("pages", "body_pages", "text_chars", "report")}
    return _finish(out_dir, row, ROOT / row["raw_file_path"], text, PDF_OUTLINE_RULES_V2, {**keep_f, "excluded_chars_by_kind": exk})


_DOT_LEADER = re.compile(r"(\.\s*){6,}\s*\d*\s*$|^[\s.]{6,}$")
_EX_HEAD = re.compile(r"(?i)^(exercises?|review questions|discussion questions|critical thinking questions|study questions|"
                      r"questions for (review|discussion))\b[^.?!]{0,50}$")
_EX_ITEM = re.compile(r"^\s*(\d{1,2}|[a-h])[.)]\s+\S")
_SEC_HEAD = re.compile(r"^(\d{1,2}\.\d{1,2}\s+[A-Z]|chapter \d+\b|key takeaways$|chapter summary$|learning objectives$)", re.I)


def drop_exercise_blocks(text: str, end_rule: str = "v1") -> tuple[str, dict]:
    """'Exercises…/…Questions'로 시작하는 짧은 제목 바로 뒤(3줄 안)에 번호 문항이 오면, 다음 절 제목 전까지 제외.
    점선 목차 줄(. . . . 12)도 제거."""
    L = text.split("\n")
    out, i, n_blk, ex_chars, dot_chars = [], 0, 0, 0, 0
    while i < len(L):
        l = L[i]
        if _DOT_LEADER.search(l):
            dot_chars += len(l); i += 1; continue
        if _EX_HEAD.match(l.strip()) and any(_EX_ITEM.match(x) for x in L[i + 1:i + 4]):
            j = i + 1
            while j < len(L) and not _SEC_HEAD.match(L[j].strip()) and j - i < 400:
                if end_rule == "v2" and j > i + 1 and not _EX_ITEM.match(L[j]) and re.search(r"[?.!)”\"]$", L[j - 1].rstrip()) \
                        and not re.match(r"^[a-z]", L[j].strip()):
                    break                                       # v2: 문항 목록이 끝난 뒤 번호 없는 새 문장·제목에서 멈춤
                j += 1
            n_blk += 1; ex_chars += sum(len(x) for x in L[i:j]); i = j; continue
        out.append(l); i += 1
    # 번호 + 물음표로 끝나는 줄이 3줄 이상 이어지면(이어지는 줄 포함) 질문 목록으로 제외
    Q = re.compile(r"^\s*\d{1,3}[.)]\s.*\?\s*$")
    res, k = [], 0
    while k < len(out):
        if Q.match(out[k]):
            j, nq = k, 0
            while j < len(out) and (Q.match(out[j]) or (nq and not _EX_ITEM.match(out[j]) and len(out[j]) < 120 and out[j].rstrip().endswith("?"))):
                nq += bool(Q.match(out[j])); j += 1
            if nq >= 3:
                n_blk += 1; ex_chars += sum(len(x) for x in out[k:j]); k = j; continue
        res.append(out[k]); k += 1
    return "\n".join(res), {"exercise_blocks": n_blk, "exercise_chars": ex_chars, "dot_leader_chars": dot_chars}


PDF_RULES_V6Q = "pdf-v6q: pdf-v6p + '연습·질문' 제목 뒤 번호 문항 묶음(다음 절 제목 전까지)·번호 질문 3줄 이상 목록·점선 목차 줄 제외"


def build_pdf_v6q(out_dir: Path, row: dict) -> dict:
    rec = build_pdf_v6p(out_dir, row)
    p = ROOT / rec["processed_file"]
    text, st = drop_exercise_blocks(p.read_text(encoding="utf-8"))
    exk = dict(rec["excluded_chars_by_kind"])
    if st["exercise_chars"]:
        exk["section"] = exk.get("section", 0) + st["exercise_chars"]
        rec["report"]["sections"] += [{"heading": "Exercises (번호 문항 묶음)", "chars": st["exercise_chars"] // max(1, st["exercise_blocks"])}] * st["exercise_blocks"]
    if st["dot_leader_chars"]:
        exk["credit/header line"] = exk.get("credit/header line", 0) + st["dot_leader_chars"]
    keep = {k: rec[k] for k in ("pages", "body_pages", "text_chars", "max_index_like_run_left", "report")}
    return _finish(out_dir, row, ROOT / row["raw_file_path"], text, PDF_RULES_V6Q, {**keep, "excluded_chars_by_kind": exk})


def build_pdf_outline_v2b(out_dir: Path, row: dict) -> dict:
    """pdf-outline-v2 + 점선 목차 줄·'연습·질문' 번호 문항 묶음 제외 (책갈피에 없는 연습 구간 대비)."""
    rec = build_pdf_outline_v2(out_dir, row)
    p = ROOT / rec["processed_file"]
    text, st = drop_exercise_blocks(p.read_text(encoding="utf-8"))
    exk = dict(rec["excluded_chars_by_kind"])
    exk["section"] = exk.get("section", 0) + st["exercise_chars"]
    exk["credit/header line"] = exk.get("credit/header line", 0) + st["dot_leader_chars"]
    keep = {k: rec[k] for k in ("pages", "body_pages", "text_chars", "report")}
    return _finish(out_dir, row, ROOT / row["raw_file_path"], text,
                   PDF_OUTLINE_RULES_V2 + " + 점선 목차 줄·'연습·질문' 번호 문항 묶음 제외 (pdf-outline-v2b)", {**keep, "excluded_chars_by_kind": exk})


PB_EXPORT_RULES = ("pressbooks-export-html-v1: Pressbooks 전체 내보내기 HTML — 장(chapter) 블록만 사용(앞부분·부·뒷부분 제외), "
                   "제목이 참고문헌·추가 읽기·연습·질문·미주인 구간은 다음 제목 전까지 제외, H5P·이미지 태그 제거, 번호 질문 3줄 이상 목록 제외")
_PB_DROP = re.compile(r"(?i)^(references|further readings?|bibliography|works cited|notes|endnotes|exercises?( and critical thinking)?|"
                      r"review questions|discussion questions|questions( for (reflection|discussion|review))?|study questions)\s*:?$")


def build_pressbooks_export_html_v1(out_dir: Path, row: dict) -> dict:
    raw = ROOT / row["raw_file_path"]
    s = raw.read_text(encoding="utf-8", errors="replace")
    starts = [(m.start(), m.group(1)) for m in re.finditer(r'<div class="(front-matter|part|chapter|back-matter)\b', s)]
    exk, sections, kept, n_h5p = {}, [], [], len(re.findall(r'(?i)class="h5p-iframe', s))
    for k, (pos, kind) in enumerate(starts):
        block = s[pos: starts[k + 1][0] if k + 1 < len(starts) else len(s)]
        block = re.sub(r"(?is)<h[1-6][^>]*>(.*?)</h[1-6]>", lambda m: "\n§H§" + re.sub(r"<[^>]+>", " ", m.group(1)) + "\n", block)
        text = _html_text(block)
        if kind != "chapter":
            exk["front_matter"] = exk.get("front_matter", 0) + len(text)
            continue
        out, skip = [], False
        for l in text.splitlines():
            if l.startswith("§H§"):
                h = l[3:].strip()
                skip = bool(_PB_DROP.match(h))
                if skip:
                    sections.append({"heading": h, "chars": 0})
                    continue
                out.append(h)
                continue
            if skip:
                sections[-1]["chars"] += len(l)
                exk["section"] = exk.get("section", 0) + len(l)
                continue
            out.append(l)
        kept.append("\n".join(out))
    text, st = drop_exercise_blocks("\n\n".join(kept), end_rule="v2")
    if st["exercise_chars"]:
        exk["section"] = exk.get("section", 0) + st["exercise_chars"]
    return _finish(out_dir, row, raw, text, PB_EXPORT_RULES,
                   {"pages": None, "body_pages": None, "text_chars": len(_html_text(s)), "excluded_chars_by_kind": exk,
                    "report": {"sections": sections, "boxes": [], "end": "없음", "h5p_removed": n_h5p}})


PDF_PLAIN_RULES = "pdf-plain-v1: 법령 등 연습·해답이 없는 공문서 PDF — 전체 텍스트, 여러 쪽에 반복되는 머리말·쪽 번호 줄만 제거"


def build_pdf_plain_v1(out_dir: Path, row: dict) -> dict:
    import pymupdf
    from collections import Counter
    raw = ROOT / row["raw_file_path"]
    doc = pymupdf.open(str(raw))
    lines = [l.strip() for p in doc for l in p.get_text().splitlines() if l.strip()]
    freq = Counter(lines)
    rep = {l for l, c in freq.items() if c >= max(5, len(doc) // 5) and len(l) < 80}
    kept, drop = [], 0
    for l in lines:
        if l in rep or re.fullmatch(r"\d{1,4}|[ivxlc]{1,6}", l):
            drop += len(l)
        else:
            kept.append(l)
    return _finish(out_dir, row, raw, "\n".join(kept), PDF_PLAIN_RULES,
                   {"pages": len(doc), "body_pages": [1, len(doc)], "text_chars": sum(len(l) for l in lines),
                    "excluded_chars_by_kind": {"credit/header line": drop}, "report": {"sections": [], "boxes": [], "end": "없음"}})


PDF_RULES_V6R = ("pdf-v6r: pdf-v6q와 같되 '연습·질문' 번호 문항 묶음의 끝을 '문항 목록이 끝난 뒤 번호 없는 새 문장·제목'에서도 멈추게 함 "
                 "(v6q는 절 제목이 없으면 최대 400줄까지 본문을 지울 수 있었음)")


def build_pdf_v6r(out_dir: Path, row: dict) -> dict:
    rec = build_pdf_v6p(out_dir, row)
    p = ROOT / rec["processed_file"]
    text, st = drop_exercise_blocks(p.read_text(encoding="utf-8"), end_rule="v2")
    exk = dict(rec["excluded_chars_by_kind"])
    if st["exercise_chars"]:
        exk["section"] = exk.get("section", 0) + st["exercise_chars"]
        rec["report"]["sections"] += [{"heading": "Exercises (번호 문항 묶음)", "chars": st["exercise_chars"] // max(1, st["exercise_blocks"])}] * st["exercise_blocks"]
    if st["dot_leader_chars"]:
        exk["credit/header line"] = exk.get("credit/header line", 0) + st["dot_leader_chars"]
    keep = {k: rec[k] for k in ("pages", "body_pages", "text_chars", "max_index_like_run_left", "report")}
    return _finish(out_dir, row, ROOT / row["raw_file_path"], text, PDF_RULES_V6R, {**keep, "excluded_chars_by_kind": exk})


# ── 목차(TOC) 블록 제외 (2026-11-26, Baseline v0) ───────────────────────────────────────────
# 'CONTENTS' / 'TABLE OF CONTENTS' 제목 줄에서 시작해, 뒤 4줄 안에 점선 리더(..... 또는 ……) 줄이 있는 동안 이어지는 구간
# (목차 안의 쪽 번호·장 제목 줄 'VII', 'RULES', 'Article I. …:'처럼 점선 없는 줄이 최대 3줄 끼어 있어도 이어지고,
#  여러 쪽 목차의 반복 'CONTENTS' 제목도 같은 블록으로 본다).
# 점선 줄이 3개 이상인 블록만 목차로 본다. 지운 목차 원문은 가공 기록 JSON(toc_blocks)에 그대로 남긴다 (원본 raw_sources는 그대로).
TOC_HEAD = re.compile(r"(?i)^\s*(table of contents|contents)\s*$")
TOC_LEADER = re.compile(r"(\.\s?){5,}|…{2,}|(…\s?\.?){3,}")


def drop_toc_blocks(text: str) -> tuple[str, list[dict]]:
    lines = text.split("\n")
    drop, blocks = set(), []
    i = 0
    while i < len(lines):
        if TOC_HEAD.match(lines[i]) and i not in drop:
            j = i + 1
            while j < len(lines) and any(TOC_LEADER.search(x) or TOC_HEAD.match(x) for x in lines[j:j + 4]):   # 다음 쪽의 반복 'CONTENTS' 제목도 같은 목차
                j += 1
            n_leader = sum(1 for x in lines[i + 1:j] if TOC_LEADER.search(x))
            if n_leader >= 3:
                drop.update(range(i, j))
                blk = "\n".join(lines[i:j])
                blocks.append({"first_line": i, "last_line": j - 1, "leader_lines": n_leader, "chars": len(blk), "text": blk})
                i = j
                continue
        i += 1
    return "\n".join(x for k, x in enumerate(lines) if k not in drop), blocks


def _with_toc_dropped(out_dir: Path, row: dict, rec: dict, rules: str) -> dict:
    p = ROOT / rec["processed_file"]
    text, blocks = drop_toc_blocks(p.read_text(encoding="utf-8"))
    exk = dict(rec["excluded_chars_by_kind"])
    if blocks:
        exk["table_of_contents"] = sum(b["chars"] for b in blocks)
    keep = {k: rec[k] for k in ("pages", "body_pages", "text_chars", "max_index_like_run_left", "report") if k in rec}
    return _finish(out_dir, row, ROOT / row["raw_file_path"], text, rules,
                   {**keep, "excluded_chars_by_kind": exk, "toc_blocks": blocks})


PDF_PLAIN_RULES_V2 = PDF_PLAIN_RULES.replace("pdf-plain-v1:", "pdf-plain-v2: pdf-plain-v1 + 목차(TOC) 블록 제외 —")
PDF_RULES_V6S = "pdf-v6s: pdf-v6r + 목차(TOC) 블록 제외 ('CONTENTS' 제목 줄부터 점선 리더 항목이 이어지는 구간(점선 없는 줄 최대 3줄 허용), 원문은 기록 JSON toc_blocks에 보존)"


def build_pdf_plain_v2(out_dir: Path, row: dict) -> dict:
    return _with_toc_dropped(out_dir, row, build_pdf_plain_v1(out_dir, row), PDF_PLAIN_RULES_V2)


def build_pdf_v6s(out_dir: Path, row: dict) -> dict:
    return _with_toc_dropped(out_dir, row, build_pdf_v6r(out_dir, row), PDF_RULES_V6S)


# ── 목차(TOC) 블록 제외 v2 (2026-11-26, Baseline v0) ────────────────────────────────────────
# v1(drop_toc_blocks)은 점선 리더가 있는 목차만 잡았다. v2는 v1에 더해 점선 없는 목차 두 가지를 뺀다.
#  (b) 'CONTENTS'/'TABLE OF CONTENTS' 제목 줄(문서 앞 15% 안)부터, 목차 첫 항목 제목이 본문 제목으로 다시 나오는 줄 직전까지.
#      다시 나오는 줄 바로 앞의 'Chapter N'·'Part N' 같은 본문 장 번호 줄은 본문으로 남긴다.
#      안전장치: 구간의 모든 줄이 100자 이하이고, 마침표로 끝나는 60자 넘는 문장 줄(점선 리더 줄 제외)이 없고, 600줄 이하일 때만 뺀다.
#  (c) 문서 맨 앞에 남은 'Chapter N: 제목' 목차 항목 줄 (2줄 이상 연속, 각 제목이 뒤 본문에 줄로 다시 나올 때만).
# 지운 목차 원문은 가공 기록 JSON(toc_blocks)에 그대로 남긴다 (원본 raw_sources는 그대로).
_TOC_SKIP = re.compile(r"(?i)^\s*([ivxlcdm]+|\d{1,4}|table of contents|contents)\s*$")
_BODY_NO = re.compile(r"(?i)^\s*(chapter|part|unit)\s+([\dIVXL]+)\.?\s*$")
_TRAIL_LEADER = re.compile(r"(\.\s?){3,}\s*$")                       # 줄 끝 점선 (". . . .")
_TOC_CHAPTER_LINE = re.compile(r"(?i)^\s*(chapter|part|unit)\s+\d{1,2}\s*[:.]\s+(\S.{0,80})$")


def _norm(s: str) -> str:
    return re.sub(r"\s+", " ", s).strip().casefold()


def drop_toc_blocks_v2(text: str) -> tuple[str, list[dict]]:
    text, blocks = drop_toc_blocks(text)
    for b in blocks:
        b["kind"] = "dot_leader"
    lines = text.split("\n")
    drop: set[int] = set()
    limit = max(1, int(len(lines) * 0.15))
    for i in range(min(limit, len(lines))):
        if i in drop or not TOC_HEAD.match(lines[i]):
            continue
        first = next((j for j in range(i + 1, min(i + 20, len(lines))) if not _TOC_SKIP.match(lines[j]) and len(lines[j].strip()) >= 4), None)
        if first is None:
            continue
        title = _norm(lines[first])
        k = next((j for j in range(first + 1, min(i + 601, len(lines))) if _norm(lines[j]) == title), None)
        if k is None:
            continue
        while k - 1 > first and _BODY_NO.match(lines[k - 1]):
            k -= 1
        seg = lines[i:k]
        if any(len(x) > 100 or (len(x) > 60 and x.rstrip().endswith(".") and not _TRAIL_LEADER.search(x)) for x in seg):
            continue
        drop.update(range(i, k))
        blk = "\n".join(seg)
        blocks.append({"kind": "heading_no_leader", "first_line": i, "last_line": k - 1, "leader_lines": 0, "chars": len(blk), "text": blk})
    j = 0
    while j < len(lines) and j not in drop and _TOC_CHAPTER_LINE.match(lines[j]):
        j += 1
    if j >= 2:
        rest = {_norm(x) for x in lines[j:]}
        if all(_norm(_TOC_CHAPTER_LINE.match(x).group(2)) in rest or _norm(x) in rest for x in lines[:j]):
            drop.update(range(0, j))
            blk = "\n".join(lines[:j])
            blocks.append({"kind": "leading_chapter_list", "first_line": 0, "last_line": j - 1, "leader_lines": 0, "chars": len(blk), "text": blk})
    return "\n".join(x for k, x in enumerate(lines) if k not in drop), blocks


# ── pressbooks-html-v2 (2026-11-26, Baseline v0) ─────────────────────────────────────────────
# v1은 H5P 퀴즈 위젯과 '?'로만 끝나는 질문 문단만 뺐다. CALI eLangdell 교재는 퀴즈·과제가 Pressbooks 상자(textbox) 안에 있어
# 'Question 1. True or false: …' 같은 문항 줄과 에세이 과제·소크라테스식 질문·가상 사례(hypothetical) 문제가 남았다.
# v2는 HTML 단계에서 다음을 통째로 뺀 뒤 v1과 같게 처리한다 (뺀 상자의 제목·글자 수·본문은 가공 기록 JSON report.boxes에 남김):
#  - class에 textbox--exercises가 있는 상자 (Check Your Understanding 퀴즈)
#  - 제목·첫 줄이 'Check/Reflect On/Expand On Your Understanding'으로 시작하거나 'Hypothetical'이 들어 있는 상자 (과제·연습 사례)
#  - 'Question Set N-M' 제목 줄, 'Sections in Chapter N' 제목과 바로 뒤 링크 목록 (장 목차)
_PB_BOX_OPEN = re.compile(r'<div class="textbox[^"]*"[^>]*>')
_PB_EX_TITLE = re.compile(r"(?i)^\s*((check|reflect on|expand on) your understanding\b|[^\n]{0,80}\bhypothetical\b)")
_PB_MK = "(?:\u2063\u00a7H[1-6]\u00a7)?"          # rag/doctree.py 구조 모드가 <h*> 뒤에 넣는 표식 (있어도 같은 결과가 나오게)
_PB_QSET = re.compile(r"(?is)<(p|h[1-6])\b[^>]*>" + _PB_MK + r"\s*(<a\b[^>]*>\s*</a>\s*)?Question Set \d+-\d+\s*</\1>")
# 'Sections in Chapter N' 제목 + 바로 뒤에 이어지는 '페이지 안 링크(#…)만 있는' 문단들
_PB_SECTIONS = re.compile(r"(?is)<h[1-6][^>]*>" + _PB_MK + r"\s*Sections in Chapter \d+\s*</h[1-6]>"
                          r"(\s*<p>(\s|<br\s*/?>|&#8211;|–|-|<a href=\"#[^\"]*\">[^<]*</a>)*</p>)+")


def _div_end(s: str, start: int) -> int:
    depth, i = 0, start
    for m in re.finditer(r"(?i)<div\b|</div\s*>", s[start:]):
        depth += 1 if m.group(0).lower().startswith("<div") else -1
        if depth == 0:
            return start + m.end()
    return len(s)


def strip_pressbooks_exercises(s: str) -> tuple[str, list[dict]]:
    out, rep, pos = [], [], 0
    for m in _PB_BOX_OPEN.finditer(s):
        if m.start() < pos:
            continue
        end = _div_end(s, m.start())
        box = s[m.start():end]
        txt = _html_text(box)
        if "textbox--exercises" in m.group(0) or _PB_EX_TITLE.match(re.sub(_PB_MK, "", txt)):
            out.append(s[pos:m.start()])
            rep.append({"kind": "exercise_box", "title": txt.split("\n", 1)[0][:120], "chars": len(txt), "text": txt})
            pos = end
    out.append(s[pos:])
    s = "".join(out)
    for rx, kind in ((_PB_QSET, "exercise_box"), (_PB_SECTIONS, "table_of_contents")):
        def _cut(mm, kind=kind):
            t = _html_text(mm.group(0))
            rep.append({"kind": kind, "title": t.split("\n", 1)[0][:120], "chars": len(t), "text": t})
            return "\n"
        s = rx.sub(_cut, s)
    return s, rep


PRESSBOOKS_RULES_V2 = ("pressbooks-html-v2: pressbooks-html-v1 + HTML 단계에서 연습 상자(textbox--exercises, 'Check/Reflect On/Expand On Your "
                       "Understanding'·'Hypothetical' 상자)·'Question Set' 제목·'Sections in Chapter N' 장 목차 제외 (뺀 원문은 report.boxes)")


def build_pressbooks_html_v2(out_dir: Path, row: dict) -> dict:
    return build_pressbooks_html_v1(out_dir, row, _pre=strip_pressbooks_exercises, _rules=PRESSBOOKS_RULES_V2)


# ── 목차 v2를 적용한 규칙 (2026-11-26) ──────────────────────────────────────────────────────
def _with_toc_dropped_v2(out_dir: Path, row: dict, rec: dict, rules: str) -> dict:
    p = ROOT / rec["processed_file"]
    text, blocks = drop_toc_blocks_v2(p.read_text(encoding="utf-8"))
    exk = dict(rec["excluded_chars_by_kind"])
    if blocks:
        exk["table_of_contents"] = exk.get("table_of_contents", 0) + sum(b["chars"] for b in blocks)
    keep = {k: rec[k] for k in ("pages", "body_pages", "text_chars", "max_index_like_run_left", "report") if k in rec}
    return _finish(out_dir, row, ROOT / row["raw_file_path"], text, rules,
                   {**keep, "excluded_chars_by_kind": exk, "toc_blocks": blocks})


TOC_V2_NOTE = ("목차(TOC) v2 제외 — 점선 목차 블록 + 점선 없는 'CONTENTS' 목차(첫 항목 제목이 본문에 다시 나오기 전까지) + "
               "문서 맨 앞 'Chapter N: 제목' 목차 잔여 줄, 원문은 기록 JSON toc_blocks에 보존")
PDF_OUTLINE_RULES_V2C = "pdf-outline-v2c: pdf-outline-v2b + " + TOC_V2_NOTE
PDF_RULES_V6QT = "pdf-v6qt: pdf-v6q + " + TOC_V2_NOTE


def build_pdf_outline_v2c(out_dir: Path, row: dict) -> dict:
    return _with_toc_dropped_v2(out_dir, row, build_pdf_outline_v2b(out_dir, row), PDF_OUTLINE_RULES_V2C)


def build_pdf_v6qt(out_dir: Path, row: dict) -> dict:
    return _with_toc_dropped_v2(out_dir, row, build_pdf_v6q(out_dir, row), PDF_RULES_V6QT)


# ── Corpus v2(=v7 회차, 2026-11-27) 가공 규칙 ─────────────────────────────────────────────────
# 공통 원칙(기존과 같음): 원본은 그대로, 목차·색인·연습·해답·참고문헌 구간은 검색용 가공본에서 뺀다. 이미지는 인덱싱하지 않는다.
def _plain_html_text(h: str) -> str:
    import html as _h
    h = re.sub(r"(?is)<(script|style|noscript|figure|figcaption|svg|form|nav|header|footer|iframe)\b.*?</\1>", " ", h)
    h = re.sub(r"(?is)<img\b[^>]*>", " ", h)
    h = re.sub(r"(?is)<sup\b[^>]*>.*?</sup>", "", h)                 # 각주 번호
    h = re.sub(r"(?i)</?(p|div|h[1-6]|li|blockquote|tr|br|section|table|ul|ol|article)\b[^>]*>", "\n", h)
    t = _h.unescape(re.sub(r"<[^>]+>", " ", h))
    return "\n".join(re.sub(r"[ \t ]+", " ", l).strip() for l in t.splitlines() if l.strip())


YAWP_RULES = ("yawp-html-v1: The American Yawp 장 HTML — 본문(entry-content)만, 'Primary Sources'·'Reference Material' 절부터 끝까지 제외"
              "(1차 사료 목록·참고문헌·추천 도서), 그림·캡션·각주 번호·사이트 메뉴 제거")


def build_yawp_html_v1(out_dir: Path, row: dict) -> dict:
    raw = ROOT / row["raw_file_path"]
    s = raw.read_text(encoding="utf-8", errors="replace")
    m = re.search(r'(?is)<div[^>]+class="[^"]*entry-content[^"]*"[^>]*>(.*)', s)
    body = m.group(1) if m else s
    cut = re.search(r"(?is)<h[1-6][^>]*>(?:(?!</h[1-6]>).){0,200}?(Primary(?:&nbsp;|\s)+Sources|Reference(?:&nbsp;|\s)+Material)", body)
    excluded = len(_plain_html_text(body[cut.start():])) if cut else 0
    body = body[:cut.start()] if cut else body
    body = re.split(r'(?is)<nav\b|class="post-navigation', body)[0]
    title = re.search(r"(?is)<title>(.*?)</title>", s)
    import html as _h
    head = _h.unescape(title.group(1)).split("|")[0].strip() if title else ""
    text = (head + "\n" if head else "") + _plain_html_text(body)
    text = "\n".join(l for l in text.split("\n") if not re.match(r"^\* ?NOTE: You are viewing a chapter from the archived", l))   # 사이트 안내 문구
    return _finish(out_dir, row, raw, text, YAWP_RULES,
                   {"pages": None, "body_pages": None, "text_chars": len(_plain_html_text(s)),
                    "excluded_chars_by_kind": {"section": excluded}, "report": {"sections": [{"heading": "Primary Sources~Reference Material", "chars": excluded}],
                                                                               "boxes": [], "end": "Primary Sources 절 앞"}})


NARA_RULES = "nara-html-v1: 미국 국립문서보관소 건국 문서 원문 전사(transcript) HTML — 본문(main)의 'Note: The following text is a transcription' 줄부터 'Back to Main … Page' 앞까지, 사이트 메뉴 줄 제거"


def build_nara_html_v1(out_dir: Path, row: dict) -> dict:
    raw = ROOT / row["raw_file_path"]
    s = raw.read_text(encoding="utf-8", errors="replace")
    m = re.search(r"(?is)<main\b[^>]*>(.*?)</main>", s)
    body = m.group(1) if m else s
    text = _plain_html_text(body)
    st = re.search(r"(?m)^Note: The following text is a transcription", text)
    text = text[st.start():] if st else text
    en = re.search(r"(?m)^(Back to Main .*Page|Return to Main .*Page)$", text)
    text = text[:en.start()].rstrip() if en else text
    text = re.split(r"(?m)^Shop the Archives", text)[0]
    lines = [l for l in text.split("\n") if l not in ("Top", "Print This Page", "Skip to main content", "×", "Close", "Enlarge", "-->")]
    while lines and re.match(r"^(AMENDMENT [IVXL]+|Section \d+\.)$", lines[-1]):      # 페이지 끝 조항 목차(링크 목록)
        lines.pop()
    text = "\n".join(lines).rstrip()
    text = re.sub(r"(?:\n\W*(?:AMENDMENT\s+[IVXL]+|Section\s+\d+\.)\W*){4,}\s*$", "", text)   # 끝 조항 목차가 남은 경우
    return _finish(out_dir, row, raw, text, NARA_RULES,
                   {"pages": None, "body_pages": None, "text_chars": len(_plain_html_text(s)),
                    "excluded_chars_by_kind": {"front_matter": len(_plain_html_text(s)) - len(text)}, "report": {"sections": [], "boxes": [], "end": "없음"}})


PDF_PLAIN_RULES_V3 = ("pdf-plain-v3: pdf-plain-v2 + 문서 끝 부록 구간(첫 'TABLE OF CASES' 단독 제목 줄부터 끝까지: 판례 목록·색인) 제외 — "
                      "책갈피 없는 정부 간행 주석서용")


def build_pdf_plain_v3(out_dir: Path, row: dict) -> dict:
    rec = build_pdf_plain_v2(out_dir, row)
    p = ROOT / rec["processed_file"]
    t = p.read_text(encoding="utf-8")
    m = None
    for mm in re.finditer(r"(?m)^\s*TABLE OF CASES\s*$", t):
        if mm.start() > len(t) * 0.8:
            m = mm
            break
    exk = dict(rec["excluded_chars_by_kind"])
    if m:
        exk["back_matter(index/answer_key)"] = len(t) - m.start()
        t = t[:m.start()].rstrip()
    keep = {k: rec[k] for k in ("pages", "body_pages", "text_chars", "report", "toc_blocks") if k in rec}
    return _finish(out_dir, row, ROOT / row["raw_file_path"], t, PDF_PLAIN_RULES_V3, {**keep, "excluded_chars_by_kind": exk})
