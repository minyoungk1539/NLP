"""외부 자료 관리 명령 (rag/corpus_manager.py). 외부 자료는 반드시 이 명령으로만 추가·삭제·교체한다.

처음 한 번
    python scripts/corpus.py init                      # corpus/ 폴더·설정·Manifest·위키 정책(승인 전) 생성
상태
    python scripts/corpus.py status                    # 자료 수·상태·Corpus 버전·검토 대기 목록
추가 (원본 보관 + 출처 기록 + 평가 문항 겹침 검사 + 권리 판정. 승인 전에는 인덱싱 안 함)
    python scripts/corpus.py add-wiki "Neoteny" --domain History --basis "topic: human evolution"
    python scripts/corpus.py add-file 파일.pdf --id openstax-psych --title ... --author ... --domain Psychology \
        --url https://... --retrieved 2026-11-24 --method "PDF download"
권리 검토 (파일 자료, 또는 정책 승인 전의 위키 자료)
    python scripts/corpus.py rights-template openstax-psych      # corpus/review/<id>_rights.json 생성 → 채우기
    python scripts/corpus.py rights openstax-psych --from corpus/review/openstax-psych_rights.json --by 이름
위키백과 정책 (사람이 근거를 확인한 뒤에만 켠다)
    python scripts/corpus.py policy show
    python scripts/corpus.py policy set ai_rag confirmed --finding "..." --evidence "..." --by 이름
    python scripts/corpus.py policy enable --by 이름     # 이후 add-wiki 문서는 라이선스가 맞으면 자동 approved
    python scripts/corpus.py recheck-wiki               # 이미 받은 위키 자료를 정책으로 다시 판정 (API 호출 없음)
반영 (approved만 임베딩. 새 임베딩이 필요하면 예상 비용을 보여 주고 --yes가 있어야 진행)
    python scripts/corpus.py sync [--yes]
보류·삭제·복원 (원본은 지우지 않음. Chroma에서는 바로 빠짐)
    python scripts/corpus.py hold <id> --reason ...
    python scripts/corpus.py remove <id> --reason ...
    python scripts/corpus.py restore <id> --reason ...
제출 준비
    python scripts/corpus.py prepare-upload             # corpus/upload/ = 클라우드에 올릴 실제 사용 원본만
    python scripts/corpus.py audit                      # corpus/audit_report.md (PASS / FAIL / NEEDS REVIEW)
복원 (API 없이 스냅샷에서)
    python scripts/corpus.py restore-snapshot <ext-버전> --to 빈폴더

옵션: --base(관리 폴더, 기본 corpus) --db(Chroma 폴더, 기본 chroma_db) --mock(API 없이 시험용 임베딩) --by(작업자 이름)
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from rag.corpus_manager import CORPUS, RIGHT_ITEMS, VERDICTS, CorpusManager, refresh_evidence  # noqa: E402


def make(a) -> CorpusManager:
    emb = None
    if a.mock:
        from rag.embeddings import MockEmbedder
        emb = MockEmbedder()
    mgr = CorpusManager(base=a.base, db=a.db, embedder=emb, actor=a.by or "user")
    if a.cmd != "init" and not mgr.manifest_p.exists():
        raise SystemExit(f"{mgr.base}가 초기화되지 않았다 → python scripts/corpus.py init")
    return mgr


def show_status(mgr: CorpusManager) -> None:
    m = mgr.manifest()
    ext = [r for r in m.values() if r["category"] == "external"]
    print(f"Corpus 버전 {mgr.corpus_version(m)} · 컬렉션 {mgr.cfg['collection']} · 외부 자료 {len(ext)}개")
    for st in ("indexed", "approved_pending_index", "pending_review", "on_hold", "removed"):
        rows = [r for r in ext if r["ingestion_status"] == st]
        if rows:
            print(f"  {st} {len(rows)}: " + ", ".join(f"{r['source_id']}({r['title'][:30]})" for r in rows[:8]))
    pol = mgr.policy().get("wikipedia_api", {})
    open_items = [k for k, it in pol.get("items", {}).items() if it.get("verdict") not in ("confirmed", "not_applicable")]
    print(f"위키백과 정책 enabled={pol.get('enabled')} · 확인 필요 항목 {open_items or '없음'}")
    for r in [x for x in m.values() if x["category"] != "external"]:
        print(f"  (수업 제공) {r['source_id']}: {r['title']} active={r['active']}")


def do_sync(mgr: CorpusManager, yes: bool, allow_embedding: bool = True) -> None:
    if allow_embedding:
        plan = mgr.plan_embedding()
        budget = float(mgr.cfg.get("embedding_budget_usd", 0) or 0)
        if plan["to_embed_chunks"] and mgr.embedder is None and plan["est_cost_usd"] > budget:
            print(f"새로 임베딩할 청크 {plan['to_embed_chunks']}개, 추정 ${plan['est_cost_usd']} > 승인 한도 ${budget} "
                  "→ 임베딩하지 않음 (사용자 재승인 필요)")
            sys.exit(2)
        if plan["to_embed_chunks"] and not yes and mgr.embedder is None:
            print(f"새로 임베딩할 청크 {plan['to_embed_chunks']}개 (약 {plan['est_tokens']:,} 토큰, 추정 "
                  f"${plan['est_cost_usd']}) → 진행하려면 --yes")
            sys.exit(2)
    res = mgr.sync(allow_embedding=allow_embedding)
    print(f"반영: 추가 {res['added']} 수정 {res['changed']} 삭제 {res['removed']} metadata {res['meta_updated']} "
          f"| 새 임베딩 {res['stats']['embedded_chunks']}청크, 재사용 {res['stats']['reused_chunks']}청크 "
          f"| Corpus {res['corpus_version']} | 스냅샷 {res['snapshot']}")
    st = mgr._store()
    for sid in res["removed"]:
        left = len(st.col.get(where={"source_id": sid})["ids"])
        print(f"  삭제 확인 {sid}: 남은 청크 {left}개 → {'검색 대상에서 빠짐' if left == 0 else '남아 있음!'}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default=str(CORPUS))
    ap.add_argument("--db", default=None)
    ap.add_argument("--mock", action="store_true")
    ap.add_argument("--by", default="")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("init")
    sub.add_parser("status")
    w = sub.add_parser("add-wiki")
    w.add_argument("titles", nargs="+")
    w.add_argument("--domain", default="unknown")
    w.add_argument("--basis", default="user_request", help="왜 이 자료를 골랐는지 (평가 문항을 보고 골랐다면 그대로 적기)")
    w.add_argument("--notes", default="")
    f = sub.add_parser("add-file")
    f.add_argument("path")
    f.add_argument("--id", required=True)
    for k in ("title", "author", "domain", "url", "retrieved", "method", "version", "basis", "notes"):
        f.add_argument(f"--{k}", default="unknown" if k not in ("version", "notes", "basis") else "")
    rt = sub.add_parser("rights-template")
    rt.add_argument("source_id")
    r = sub.add_parser("rights")
    r.add_argument("source_id")
    r.add_argument("--from", dest="src", required=True)
    sub.add_parser("recheck-wiki")
    p = sub.add_parser("policy")
    p.add_argument("action", choices=["show", "set", "enable", "disable"])
    p.add_argument("item", nargs="?")
    p.add_argument("verdict", nargs="?")
    p.add_argument("--finding", default="")
    p.add_argument("--evidence", default="")
    for name in ("hold", "remove", "restore"):
        x = sub.add_parser(name)
        x.add_argument("source_id")
        x.add_argument("--reason", required=True)
    s = sub.add_parser("sync")
    s.add_argument("--yes", action="store_true")
    sub.add_parser("prepare-upload")
    sub.add_parser("audit")
    rs = sub.add_parser("restore-snapshot")
    rs.add_argument("version")
    rs.add_argument("--to", required=True)
    sq = sub.add_parser("search")
    sq.add_argument("query")
    sq.add_argument("--k", type=int, default=5)
    sub.add_parser("evidence-refresh")
    sc = sub.add_parser("set-contact")
    sc.add_argument("contact", help="팀 공용 이메일 또는 프로젝트용 위키백과 사용자 페이지 (개인 연락처 X)")
    sub.add_parser("audit-wiki-raw")
    si = sub.add_parser("seed-inspect")
    si.add_argument("page")
    bw = sub.add_parser("build-wiki")
    bw.add_argument("--plan", default="corpus/selection/wiki_seed_plan.json")
    bw.add_argument("--dry-run", action="store_true", help="후보 목록만 만들고 문서는 받지 않음")
    a = ap.parse_args()
    mgr = make(a)

    if a.cmd == "init":
        made = mgr.init()
        mgr.write_generated()
        print("만듦:", made or "(이미 있음, 아무것도 덮어쓰지 않음)")
    elif a.cmd == "status":
        show_status(mgr)
    elif a.cmd == "add-wiki":
        import time
        for i, t in enumerate(a.titles):
            if i:
                time.sleep(mgr.cfg.get("request_interval_s", 1.0))     # API 예의: 순차, 초당 1회
            sid, msg = mgr.add_wiki(t, a.domain, a.basis, a.notes)
            print(f"{t} → {sid or '-'}: {msg}")
        mgr.write_generated()
        print("다음: approved면 `sync`, pending_review면 review/review_queue.csv 확인")
    elif a.cmd == "add-file":
        sid, msg = mgr.add_file(a.path, a.id, a.title, a.author, a.domain, a.url, a.retrieved, a.method, a.version,
                                a.basis or "user_request", a.notes)
        mgr.write_generated()
        print(f"{a.path} → {sid or '-'}: {msg}\n다음: rights-template {a.id} → 검토 → rights {a.id} --from ...")
    elif a.cmd == "rights-template":
        print("검토 파일:", mgr.rights_template(a.source_id).relative_to(ROOT))
    elif a.cmd == "rights":
        st = mgr.apply_rights(a.source_id, json.loads(Path(a.src).read_text(encoding="utf-8")), a.by or "user")
        mgr.write_generated()
        print(f"{a.source_id}: rights_status={st}" + (" → `sync`로 인덱싱" if st == "approved" else ""))
        if st != "approved":
            do_sync(mgr, False, allow_embedding=False)
    elif a.cmd == "recheck-wiki":
        print("권리 판정이 바뀐 자료:", mgr.recheck_wiki() or "없음")
        mgr.write_generated()
    elif a.cmd == "policy":
        if a.action == "show":
            pol = mgr.policy()["wikipedia_api"]
            print(f"enabled={pol['enabled']} 서명={pol['signed_off_by'] or '-'} {pol['signed_off_at']}")
            for k, lab in RIGHT_ITEMS:
                it = pol["items"][k]
                print(f"  {k:18} {VERDICTS.get(it['verdict'], it['verdict']):10} {it['finding'][:90]}")
        elif a.action == "set":
            mgr.policy_set(a.item, a.verdict, a.finding, a.evidence)
            print(f"{a.item} = {a.verdict}")
        else:
            mgr.policy_enable(a.by, a.action == "enable")
            print(f"위키백과 정책 {a.action}d → 기존 위키 자료에 적용하려면 recheck-wiki")
    elif a.cmd in ("hold", "remove", "restore"):
        mgr.set_state(a.source_id, {"hold": "on_hold", "remove": "removed", "restore": "restore"}[a.cmd], a.reason)
        mgr.write_generated()
        print(f"{a.source_id}: {a.cmd} 기록 (원본은 그대로)")
        do_sync(mgr, False, allow_embedding=False)
        if a.cmd == "restore":
            print("다시 인덱싱하려면 `sync`")
    elif a.cmd == "sync":
        do_sync(mgr, a.yes)
    elif a.cmd == "prepare-upload":
        for item, res, why in mgr.prepare_upload():
            print(f"[{res}] {item}: {why}")
        print("업로드할 폴더:", mgr.upload.relative_to(ROOT), "(업로드·공유 설정은 직접)")
    elif a.cmd == "audit":
        out = mgr.audit()
        for area, item, res, why in out:
            print(f"[{res}] {area} · {item}: {str(why)[:150]}")
        print("\n보고서:", (mgr.base / "audit_report.md").relative_to(ROOT))
    elif a.cmd == "restore-snapshot":
        print("복원한 청크:", mgr.restore(a.version, Path(a.to)))
    elif a.cmd == "search":
        st = mgr._store()
        q = (mgr.embedder or st.emb).embed_queries([a.query])[0]
        for h in st.search(q, a.k):
            print(f"[{h.rank}] {h.score:.4f} {h.chunk.chunk_id} ({h.chunk.meta['title']}) "
                  + h.chunk.text[:120].replace("\n", " "))
    elif a.cmd == "set-contact":
        from rag.corpus_manager import valid_contact, wiki_user_agent, UA_HELP
        if not valid_contact(a.contact):
            raise SystemExit("연락처 형식이 아니다.\n" + UA_HELP)
        envf = ROOT / ".env"
        lines = envf.read_text(encoding="utf-8").splitlines() if envf.exists() else []
        lines = [x for x in lines if not x.strip().startswith("WIKI_UA_CONTACT=")] + [f"WIKI_UA_CONTACT={a.contact}"]
        envf.write_text("\n".join(lines) + "\n", encoding="utf-8")
        envf.chmod(0o600)
        mgr.log("config_update", "", details="Wikimedia User-Agent 연락처를 .env(WIKI_UA_CONTACT)에 설정 (값은 기록하지 않음, git 제외)")
        masked = re.sub(r"(?<=.).(?=[^@]*@)", "*", a.contact)
        print(f"설정함 (.env, git 제외): {masked}")
        print("User-Agent 형식:", wiki_user_agent(mgr.cfg).replace(a.contact, masked))
    elif a.cmd == "audit-wiki-raw":
        sm = mgr.audit_wiki_raw()
        print(json.dumps(sm, ensure_ascii=False, indent=1))
        print("상세: corpus/review/wiki_raw_audit_files.csv, wiki_raw_audit_pages.csv (원본은 읽기만 함)")
    elif a.cmd == "seed-inspect":
        from rag.wiki_builder import fetch_seed, parse_list
        resp, path = fetch_seed(mgr, a.page)
        from collections import Counter
        cnt = Counter(" > ".join(hp) for hp, _ in parse_list(resp["parse"]["wikitext"]))
        print(f"{a.page} rev {resp['parse'].get('revid')} → {path.relative_to(ROOT)}")
        for k, v in cnt.items():
            print(f"  {v:4}  {k}")
    elif a.cmd == "build-wiki":
        from rag.wiki_builder import build
        plan = json.loads(Path(a.plan).read_text(encoding="utf-8"))
        print(json.dumps(build(mgr, plan, dry_run=a.dry_run), ensure_ascii=False, indent=1))
        if not a.dry_run:
            print("다음: `sync`로 approved 문서 임베딩 (예상 비용 먼저 표시)")
    elif a.cmd == "evidence-refresh":
        for row in refresh_evidence(mgr.evid, mgr.cfg):
            print(row["file"], row["status"])
        mgr.log("evidence_refresh", "", details="rights_evidence/ 다시 받음")
    return 0


if __name__ == "__main__":
    sys.exit(main())
