"""검색만 평가 (LLM 호출 0). 이화 개발 문항의 근거 조문(gold_ref)이 상위 k개 안에 들어오는지 측정.

    python scripts/eval_retrieval.py                       # 기본 비교표
    python scripts/eval_retrieval.py --k 3 5 8 --show-miss

근거 적중 기준: gold_ref의 조문 번호(예: 제26조, 제35조의2, 부칙(2003.2.7))가 모두 검색 청크 안에 있으면 적중.
"""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from rag.parser import load_questions  # noqa: E402
from rag.pipelines.improved import ImprovedRAG  # noqa: E402

_ART_RE = re.compile(r"제\d+조(?:의\d+)?")
_BU_RE = re.compile(r"부칙\((\d{4})\.(\d{1,2})\.(\d{1,2})\)")


def gold_keys(ref: str) -> list[re.Pattern]:
    keys = []
    for a in _ART_RE.findall(ref):
        keys.append(re.compile(re.escape(a) + r"(?![의\d])\s*\("))         # "제26조(" — 다른 조 본문 속 언급은 제외
    for y, m, d in _BU_RE.findall(ref):
        keys.append(re.compile(rf"부칙\([^)]*{y}\.\s*{int(m)}\.\s*{int(d)}"))
    return keys


def make(cfg, mock):
    V = type("V", (ImprovedRAG,), {"name": "tmp", "CFG": cfg})
    p = V(argparse.Namespace(mock=mock))
    p.setup()
    return p


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", default="data/dev/dev_all.csv")
    ap.add_argument("--k", type=int, nargs="+", default=[3, 5, 8])
    ap.add_argument("--mock", action="store_true")
    ap.add_argument("--show-miss", action="store_true")
    a = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    qs = [q for q in load_questions(a.input) if q.meta.get("domain") == "ewha" and gold_keys(q.meta.get("gold_ref", ""))]
    print(f"평가 문항 {len(qs)}개 (gold_ref에 조문 번호가 있는 이화 문항)\n")
    setups = {
        "fixed800 dense (baseline)": dict(index="ewha_fixed800", retrieval="dense"),
        "fixed800 hybrid": dict(index="ewha_fixed800", retrieval="hybrid"),
        "article dense": dict(index="ewha_article", retrieval="dense"),
        "article hybrid": dict(index="ewha_article", retrieval="hybrid"),
        "article hybrid+choice": dict(index="ewha_article", retrieval="hybrid", choice_aware=True),
    }
    print(f"{'설정':<28}" + "".join(f"  hit@{k:<3}" for k in a.k) + "  평균 컨텍스트(글자)@" + str(max(a.k)))
    for label, cfg in setups.items():
        p = make({**cfg, "top_k": max(a.k)}, a.mock)
        hits = {k: 0 for k in a.k}
        ctx_len, misses = 0, []
        for q in qs:
            res = p.retrieve(q)
            keys = gold_keys(q.meta["gold_ref"])
            for k in a.k:
                text = "\n".join(h.chunk.text for h in res[:k])
                if all(key.search(text) for key in keys):
                    hits[k] += 1
                elif k == max(a.k):
                    misses.append(q.qid)
            ctx_len += sum(len(h.chunk.text) for h in res)
        print(f"{label:<28}" + "".join(f"  {100 * hits[k] / len(qs):5.1f}%" for k in a.k) + f"  {ctx_len // len(qs):>8}")
        if a.show_miss and misses:
            print("    놓친 문항:", ", ".join(misses))


if __name__ == "__main__":
    main()
