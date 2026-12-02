"""위키백과 사전 수집·점검: MMLU 문항마다 검색어 → 문서 → 상위 발췌를 미리 받아 캐시(data/wiki_cache/)에 저장.

    python scripts/prefetch_wiki.py --input data/dev/dev_all.csv [--limit 10] [--show]

LLM 호출 없음 (위키백과 api.php + 임베딩만). 실험 실행 전에 돌려 두면 실험 중 위키 대기가 없다.
"""
from __future__ import annotations

import argparse
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from rag import config  # noqa: E402
from rag.embeddings import make_embedder  # noqa: E402
from rag.parser import load_questions  # noqa: E402
from rag.pipelines.improved import is_ewha  # noqa: E402
from rag.wiki import WikiRetriever, make_queries  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", default="data/dev/dev_all.csv")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--top-k", type=int, default=4)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--show", action="store_true", help="문항별 검색어·발췌 제목 출력")
    ap.add_argument("--out", help="문항별 결과 jsonl 저장 경로")
    args = ap.parse_args()

    qs = [q for q in load_questions(args.input) if not is_ewha(q)][: args.limit]
    wr = WikiRetriever(make_embedder(), top_k=args.top_k)

    def one(q):
        try:
            text, info = wr.background(q)
            return q, info, None
        except Exception as e:
            return q, [], repr(e)

    rows = []
    with ThreadPoolExecutor(args.workers) as ex:
        for i, (q, info, err) in enumerate(ex.map(one, qs), 1):
            rows.append({"qid": q.qid, "subject": q.meta.get("subject"), "queries": [x[0] for x in make_queries(q.stem, q.options)],
                         "hits": info, "error": err})
            if args.show:
                print(f"\n[{q.qid}] {q.stem[:120]!r}")
                print("  queries:", [x[0] for x in make_queries(q.stem, q.options)][:4])
                print("  hits:", [(h['title'], h['score']) for h in info], err or "")
            elif i % 10 == 0:
                print(f"{i}/{len(qs)}", flush=True)
    errs = sum(1 for r in rows if r["error"])
    print(f"완료 {len(rows)}문항, 오류 {errs}")
    if args.out:
        Path(args.out).write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows), encoding="utf-8")


if __name__ == "__main__":
    main()
