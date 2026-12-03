"""Corpus 릴리스 무결성 검증 (API 호출 없음). sync가 끝난 뒤에만 실행 (Chroma 동시 접근 금지).

사용: .venv/bin/python scripts/verify_corpus_release.py --base ext-726da128af --out runs/corpus_v4/verify.json
 1. DB 청크 수 = manifest chunk_count 합 = 현재 버전 스냅샷, ID 집합 일치, manifest corpus_version 하나
 2. 모든 활성 문서: DB 청크 텍스트 = 가공본(또는 원본)을 같은 청커로 다시 자른 결과
 3. 기준 릴리스(--base) 청크가 텍스트·벡터 모두 그대로인지 (새 자료 추가가 기존 청크를 건드리지 않았는지)
 4. 새 청크 벡터: 차원·길이 1·NaN 없음, 스냅샷 벡터 = DB 벡터
 5. 자기 검색 Top-1 (HNSW 인덱스), 새 청크의 최근접 이웃이 같은 자료인 비율 (벡터↔텍스트 짝 확인용, 기준 릴리스 비율과 비교)
 6. 제외(removed·on_hold) 자료 청크가 DB에 없음
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from rag.chroma_store import get_all  # noqa: E402
from rag.corpus import chunk_fixed  # noqa: E402
from rag.corpus_manager import CorpusManager  # noqa: E402
from rag.doc_store import parse_file  # noqa: E402


def load_snap(ver):
    d = ROOT / "corpus/index_snapshots" / ver
    rows = [json.loads(x) for x in (d / "chunks.jsonl").read_text(encoding="utf-8").splitlines() if x.strip()]
    return rows, np.load(d / "vectors.npy")


def nn_same_source(V, src, idx, rnd, k=600):
    samp = rnd.sample(idx, min(k, len(idx)))
    S = V[samp] @ V.T
    S[np.arange(len(samp)), samp] = -9
    return float((src[S.argmax(1)] == src[samp]).mean())


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--db", default=None, help="검증할 Chroma 폴더 (기본: corpus_config db_path). Corpus v2는 chroma_db_v2a·chroma_db_v2b")
    a = ap.parse_args()
    mgr = CorpusManager(db=(ROOT / a.db) if a.db else None)
    m = mgr.manifest()
    ver = mgr.corpus_version(m)
    st = mgr._store()
    got = get_all(st.col, ["documents", "metadatas", "embeddings"])
    ids, docs, mds = got["ids"], got["documents"], got["metadatas"]
    E = np.asarray(got["embeddings"], dtype=np.float32)
    res, fails = {"corpus_version": ver, "base": a.base}, []
    act = {s: r for s, r in m.items() if r["category"] == "external" and r["active"] == "true"}
    snap, SV = load_snap(ver)
    res["counts"] = {"db": len(ids), "manifest": sum(int(r["chunk_count"] or 0) for r in act.values()), "snapshot": len(snap),
                     "ids_equal_snapshot": sorted(ids) == sorted(r["id"] for r in snap),
                     "manifest_versions": sorted({r["corpus_version"] for r in act.values()})}
    c = res["counts"]
    if not (c["db"] == c["manifest"] == c["snapshot"] and c["ids_equal_snapshot"] and c["manifest_versions"] == [ver]):
        fails.append("counts")
    by_doc = {}
    for i, md in enumerate(mds):
        by_doc.setdefault(md["doc_id"], []).append((md["chunk_no"], i))
    desired, ch = mgr._desired(m), mgr.cfg["chunker"]
    mism = [s for s, (p, _) in desired.items()
            if [x.text for x in chunk_fixed(parse_file(p).pages, ch["size"], ch["overlap"])] != [docs[i] for _, i in sorted(by_doc.get(s, []))]]
    extra = sorted(set(by_doc) - set(desired))
    res["chunk_text_matches_processed"] = {"docs": len(desired), "mismatch": mism, "extra_docs_in_db": extra}
    if mism or extra:
        fails.append("chunk text")
    base, BV = load_snap(a.base)
    pos = {cid: i for i, cid in enumerate(ids)}
    still = set(desired)                                    # 기준 릴리스 중 지금도 활성인 자료만 비교 (보류·제외 자료는 아래에서 따로)
    cur_sha = {md["doc_id"]: md["doc_sha256"] for md in mds}
    reproc = sorted({r["metadata"]["source_id"] for r in base if r["metadata"]["source_id"] in still
                     and cur_sha.get(r["metadata"]["doc_id"]) != r["metadata"]["doc_sha256"]})   # 이번에 재가공한 자료 (위 2번에서 따로 검증)
    cmp_rows = [(k, r) for k, r in enumerate(base) if r["metadata"]["source_id"] in still and r["metadata"]["source_id"] not in reproc]
    changed = [r["id"] for k, r in cmp_rows if r["id"] not in pos or docs[pos[r["id"]]] != r["text"]
               or not np.allclose(E[pos[r["id"]]], BV[k], atol=1e-6)]
    res["base_unchanged"] = {"base_chunks": len(base), "compared_active": len(cmp_rows), "reprocessed_sources": reproc,
                             "not_compared_now_inactive": len(base) - len(cmp_rows), "changed_or_missing": len(changed),
                             "examples": changed[:5]}
    if changed:
        fails.append("base changed")
    base_ids = {r["id"] for r in base}
    new = [i for i, cid in enumerate(ids) if cid not in base_ids]
    nv = E[new] if new else np.zeros((0, E.shape[1]))
    norms = np.linalg.norm(nv, axis=1) if len(nv) else np.array([1.0])
    order = np.argsort(np.asarray(ids, dtype=object))
    res["new_vectors"] = {"new_chunks": len(new), "new_sources": sorted({mds[i]["source_id"] for i in new}), "dim": int(E.shape[1]),
                          "nan": int(np.isnan(nv).sum()), "norm_min": float(norms.min()), "norm_max": float(norms.max()),
                          "snapshot_vectors_equal_db": bool(np.allclose(SV, E[order], atol=1e-6))}
    nvr = res["new_vectors"]
    if nvr["nan"] or abs(nvr["norm_min"] - 1) > 1e-3 or abs(nvr["norm_max"] - 1) > 1e-3 or not nvr["snapshot_vectors_equal_db"]:
        fails.append("vectors")
    rnd = random.Random(0)
    sample = rnd.sample(range(len(ids)), 200) + rnd.sample(new, min(100, len(new)))
    hit = sum(1 for i in sample if st.col.query(query_embeddings=[E[i].tolist()], n_results=1, include=[])["ids"][0][0] == ids[i])
    src = np.asarray([md["source_id"] for md in mds], dtype=object)
    base_tb = [i for i, cid in enumerate(ids) if cid in base_ids and not mds[i]["source_id"].startswith("wiki-")]
    res["retrieval"] = {"self_top1": f"{hit}/{len(sample)}",
                        "new_nn_same_source": round(nn_same_source(E, src, new, rnd), 3) if new else None,
                        "base_textbook_nn_same_source": round(nn_same_source(E, src, base_tb, rnd), 3)}
    if hit < len(sample) * 0.99:
        fails.append("self retrieval")
    gone = {s for s, r in m.items() if r["ingestion_status"] in ("removed", "on_hold")} | set(mgr.hold_locks())
    leaked = sorted({md["source_id"] for md in mds} & gone)
    res["excluded_not_in_db"] = {"excluded_sources": len(gone), "found_in_db": leaked}
    if leaked:
        fails.append("excluded in db")
    res["fails"], res["verdict"] = fails, ("PASS" if not fails else "FAIL")
    out = ROOT / a.out
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(res, ensure_ascii=False, indent=1))
    return 0 if not fails else 1


if __name__ == "__main__":
    raise SystemExit(main())
