"""청커·가공본이 바뀐 뒤 활성 외부 Corpus를 새 DB 폴더에 다시 만든다 (DB 구축 규칙 절차 그대로).

DocStore.sync는 문서 파일 해시가 같으면 다시 자르지 않으므로, 청커가 바뀌면 빈 DB 폴더에 새로 만든다.
SDK 자동 재시도가 꺼져 있으므로 임베딩은 배치마다 저장해 실패해도 이어서 실행할 수 있게 하고, 실제 사용량을 기록한다.

    python scripts/rebuild_corpus.py plan                              # 새로 임베딩할 청크·글자·비용 추정 (API 없음)
    python scripts/rebuild_corpus.py embed --cap 0.15                  # 새 청크 임베딩 (passage 원본, 정규화 없음), 상한 USD
    python scripts/rebuild_corpus.py sync --db chroma_db_staging       # 미리 만든 벡터로 공식 sync (API 없음) → manifest·changelog·스냅샷·사용량 기록

청크는 현재 corpus_config 청커(rag.corpus.chunk_fixed)로 가공본(없으면 원본)에서 만든다.
같은 본문이 기존 스냅샷에 있으면 그 벡터를 재사용한다 (CorpusManager.snapshot_cache, 최신 스냅샷 우선).
권리 상태·활성 자료는 바꾸지 않는다 (approved·HOLD 잠금 제외 자료만 = CorpusManager._desired).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from rag import config  # noqa: E402
from rag.corpus import chunk_fixed  # noqa: E402
from rag.corpus_manager import CorpusManager, metered_embedder, now  # noqa: E402
from rag.doc_store import parse_file  # noqa: E402

BATCH = 32


def needed(mgr: CorpusManager) -> tuple[str, list[str]]:
    m = mgr.manifest()
    ver = mgr.corpus_version(m)
    ch = mgr.cfg["chunker"]
    cache = mgr.snapshot_cache()
    texts = []
    for sid, (path, _) in sorted(mgr._desired(m).items()):
        texts += [c.text for c in chunk_fixed(parse_file(path).pages, ch["size"], ch["overlap"])]
    return ver, [t for t in dict.fromkeys(texts) if t not in cache]


def part_dir(ver: str) -> Path:
    return ROOT / "corpus" / "index_snapshots" / f"_prebuild_{ver}"


def cmd_plan(a) -> int:
    mgr = CorpusManager()
    ver, need = needed(mgr)
    chars = sum(len(t) for t in need)
    print(json.dumps({"corpus_version": ver, "to_embed_chunks": len(need), "to_embed_chars": chars,
                      "requests": (len(need) + BATCH - 1) // BATCH,
                      "est_usd_at_155_tokens_per_800_chars": round(chars / 800 * 155 / 1e6 * 0.02, 4)}, ensure_ascii=False))
    return 0


def cmd_embed(a) -> int:
    mgr = CorpusManager()
    ver, need = needed(mgr)
    d = part_dir(ver)
    d.mkdir(parents=True, exist_ok=True)
    tp = d / "texts.jsonl"
    if tp.exists():
        if [json.loads(x) for x in tp.read_text(encoding="utf-8").splitlines()] != need:
            raise SystemExit("저장된 텍스트 목록이 지금 계산과 다르다 — 중단")
    else:
        tp.write_text("\n".join(json.dumps(t, ensure_ascii=False) for t in need), encoding="utf-8")
    up = d / "usage.json"
    usage = json.loads(up.read_text()) if up.exists() else {"tokens": 0, "requests": 0, "started_at": now()}
    e = metered_embedder()                                       # max_retries=0, 정규화 없음
    nb = (len(need) + BATCH - 1) // BATCH
    t0 = time.time()
    for b in range(nb):
        f = d / f"b{b:05d}.npy"
        if f.exists():
            continue
        batch = need[b * BATCH:(b + 1) * BATCH]
        if (usage["tokens"] + sum(len(t) for t in batch) / 3.5) / 1e6 * 0.02 > a.cap:
            print(f"[stop] 상한 ${a.cap} 도달 예상 (누적 {usage['tokens']} 토큰) — 배치 {b}/{nb}")
            return 2
        before = e.tokens
        v = e._embed(batch, config.EMBED_PASSAGE_MODEL)
        if v.shape != (len(batch), 1024) or not np.isfinite(v).all():
            raise SystemExit(f"배치 {b} 벡터 이상 {v.shape}")
        np.save(f, v.astype(np.float32))
        usage["tokens"] += e.tokens - before
        usage["requests"] += 1
        up.write_text(json.dumps(usage))
        if usage["requests"] % 100 == 0:
            print(f"[progress] {b + 1}/{nb} tokens={usage['tokens']} usd={usage['tokens'] / 1e6 * 0.02:.5f} "
                  f"{time.time() - t0:.0f}s", flush=True)
    usage["finished_at"] = now()
    up.write_text(json.dumps(usage))
    print(f"[done] {len(need)}청크, 요청 {usage['requests']}, 토큰 {usage['tokens']}, ${usage['tokens'] / 1e6 * 0.02:.6f}")
    return 0


class PrecomputedEmbedder:
    """embed 단계에서 만든 벡터만 돌려준다 (API 호출 없음). 없는 본문이 나오면 멈춘다."""
    model_id = "solar-embedding-2"

    def __init__(self, d: Path):
        texts = [json.loads(x) for x in (d / "texts.jsonl").read_text(encoding="utf-8").splitlines()]
        nb = (len(texts) + BATCH - 1) // BATCH
        vecs = np.concatenate([np.load(d / f"b{b:05d}.npy") for b in range(nb)]) if texts else np.zeros((0, 1024))
        if len(vecs) != len(texts):
            raise SystemExit("임베딩이 아직 끝나지 않았다")
        self.vec = dict(zip(texts, vecs))
        u = json.loads((d / "usage.json").read_text())
        self.tokens, self.requests = u["tokens"], u["requests"]      # sync가 embedding_usage.csv에 기록

    def embed_passages(self, texts):
        missing = [t for t in texts if t not in self.vec]
        if missing:
            raise SystemExit(f"미리 만든 벡터에 없는 청크 {len(missing)}개 — embed를 다시 실행할 것")
        return np.stack([self.vec[t] for t in texts]).astype(np.float32)

    def embed_queries(self, texts):
        raise SystemExit("sync 단계에서는 질의 임베딩을 하지 않는다")


def cmd_sync(a) -> int:
    db = ROOT / a.db
    if db.exists() and any(db.iterdir()):
        raise SystemExit(f"{a.db}가 비어 있지 않다 — 빈 폴더에만 만든다")
    probe = CorpusManager()
    ver, _ = needed(probe)
    emb = PrecomputedEmbedder(part_dir(ver))
    mgr = CorpusManager(db=db, embedder=emb, actor="user")
    res = mgr.sync(allow_embedding=True)
    print(json.dumps({k: (len(v) if isinstance(v, list) else v) for k, v in res.items()}, ensure_ascii=False, default=str))
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("plan")
    e = sub.add_parser("embed")
    e.add_argument("--cap", type=float, required=True)
    s = sub.add_parser("sync")
    s.add_argument("--db", required=True)
    a = ap.parse_args()
    return {"plan": cmd_plan, "embed": cmd_embed, "sync": cmd_sync}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
