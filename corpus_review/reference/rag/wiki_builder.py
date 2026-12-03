"""위키백과 Corpus 자동 구축: 씨앗 목록(위키백과 '중요 문서' 목록 등) → 후보 → 문서마다 corpus_manager.add_wiki 절차.

선정 원칙 (평가 문항과 무관하게, 재현 가능하게)
  - 후보는 위키백과 편집자들이 분야별로 정리한 목록 페이지(Wikipedia:Vital articles 등)의 링크에서만 고른다.
    dev·test 문항을 보고 고르지 않는다. 씨앗 페이지의 판(revid)과 원본을 corpus/selection/seeds/에 저장한다.
  - 분야 안에서는 소제목(하위 주제)을 돌아가며 하나씩 뽑아 한쪽으로 쏠리지 않게 한다 (순서 고정 → 재현 가능).
  - 문서마다 add_wiki가 원본 보관·출처 기록·평가 문항 겹침 검사·인용/외부 도입 틀 검사·라이선스 판정을 한다.
    approved(사용 가능)가 분야 목표 수에 이르거나 시도 한도에 닿으면 멈춘다. 검토 대상·보류는 Corpus에 안 들어간다.
  - 위키 API는 순차(동시 요청 없음)로, 요청 사이 간격을 둔다. User-Agent 연락처가 없으면 시작하지 않는다.
"""
from __future__ import annotations

import csv
import json
import re
import time
import urllib.parse
from pathlib import Path

from .corpus_manager import CorpusManager, rel, wiki_user_agent, write_csv

SKIP_NS = re.compile(r"^(File|Image|Category|Wikipedia|WP|Template|Help|Portal|Special|Talk|User|Draft|Module):", re.I)
LINK_RE = re.compile(r"\[\[([^\]|#]+)(?:#[^\]|]*)?(?:\|[^\]]*)?\]\]")
HEAD_RE = re.compile(r"^(=+)\s*(.*?)\s*\1\s*$")


def fetch_seed(mgr: CorpusManager, page: str, use_saved: bool = True) -> tuple[dict, Path]:
    """씨앗 페이지. 이미 저장한 원본이 있으면 그것을 쓴다 (같은 판으로 재현, 요청 줄임)."""
    d0 = mgr.base / "selection" / "seeds"
    slug0 = re.sub(r"[^A-Za-z0-9]+", "_", page).strip("_")
    saved = sorted(d0.glob(f"{slug0}_rev*.json")) if d0.exists() else []
    if use_saved and saved:
        return json.loads(saved[-1].read_text(encoding="utf-8"))["response"], saved[-1]
    wiki_user_agent(mgr.cfg)                                    # 연락처 없으면 여기서 멈춤
    resp, url = mgr._wiki_get({"action": "parse", "page": page, "prop": "wikitext|revid", "redirects": 1,
                               "format": "json", "formatversion": 2})
    if "error" in resp:
        raise SystemExit(f"씨앗 페이지를 못 받음: {page}: {resp['error']}")
    d = mgr.base / "selection" / "seeds"
    d.mkdir(parents=True, exist_ok=True)
    slug = re.sub(r"[^A-Za-z0-9]+", "_", page).strip("_")
    path = d / f"{slug}_rev{resp['parse'].get('revid', 'unknown')}.json"
    if not path.exists():
        path.write_text(json.dumps({"url": url, "retrieved_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
                                    "response": resp}, ensure_ascii=False, indent=1), encoding="utf-8")
    return resp, path


def parse_list(wikitext: str) -> list[tuple[list[str], str]]:
    """목록 페이지 wikitext → [(소제목 경로, 문서 제목)]. 목록 줄(#, *)의 첫 링크만."""
    path: list[str] = []
    out = []
    for line in wikitext.splitlines():
        h = HEAD_RE.match(line.strip())
        if h:
            level = len(h.group(1))
            title = re.sub(r"\s*\(\d[\d,]*\s*(articles?|/\s*\d+)?\)\s*$", "", re.sub(r"\{\{[^}]*\}\}", "", h.group(2))).strip()
            path = path[: max(0, level - 2)] + [title]
            continue
        s = line.strip()
        if not s.startswith(("#", "*")):
            continue
        for m in LINK_RE.finditer(s):
            t = m.group(1).strip()
            if t and not SKIP_NS.match(t):
                out.append((list(path), t[0].upper() + t[1:]))
                break
    return out


def candidates(mgr: CorpusManager, plan: dict) -> dict[str, list[dict]]:
    """분야별 후보 (소제목을 돌아가며 섞은 고정 순서). 같은 제목은 먼저 나온 분야에만."""
    seen, out = set(), {}
    for domain, spec in plan["domains"].items():
        groups: dict[str, list[dict]] = {}
        for seed in spec["seeds"]:
            resp, path = fetch_seed(mgr, seed["page"])
            rx = re.compile(seed.get("heading_regex", ".*"), re.I)
            excl = re.compile(seed["exclude_heading_regex"], re.I) if seed.get("exclude_heading_regex") else None
            excl_t = re.compile(seed["exclude_title_regex"], re.I) if seed.get("exclude_title_regex") else None
            depth = seed.get("group_depth")
            for hp, title in parse_list(resp["parse"]["wikitext"]):
                joined = " > ".join(hp)
                if not rx.search(joined) or (excl and excl.search(joined)) or (excl_t and excl_t.search(title)):
                    continue
                key = (" > ".join(hp[:depth]) if depth else joined) or "(top)"
                groups.setdefault(key, []).append({"title": title, "path": joined, "seed": seed["page"],
                                                   "seed_rev": resp["parse"].get("revid"), "seed_file": rel(path)})
        order, i = [], 0
        pri = re.compile(spec["priority_regex"]) if spec.get("priority_regex") else None
        if pri:                                                  # 분야 핵심 주제를 먼저 (목록 순서대로)
            for g in groups.values():
                for c in g:
                    if pri.search(c["title"]) and c["title"] not in seen:
                        seen.add(c["title"])
                        order.append({**c, "priority": True})
        while any(i < len(g) for g in groups.values()):          # 소제목 순서대로 한 개씩 돌아가며
            for g in groups.values():
                if i < len(g) and g[i]["title"] not in seen:
                    seen.add(g[i]["title"])
                    order.append(g[i])
            i += 1
        out[domain] = order
    return out


def build(mgr: CorpusManager, plan: dict, dry_run: bool = False, log=print) -> dict:
    if plan.get("status") != "final" and not dry_run:
        raise SystemExit("씨앗 계획이 아직 draft다. seed-inspect·build-wiki --dry-run으로 후보를 확인한 뒤 status를 final로 바꿀 것")
    cands = candidates(mgr, plan)
    sel_dir = mgr.base / "selection"
    write_csv(sel_dir / "wiki_candidates.csv",
              [{"domain": d, "order": i + 1, **c} for d, cs in cands.items() for i, c in enumerate(cs)],
              ["domain", "order", "title", "path", "seed", "seed_rev", "seed_file"])
    if dry_run:
        return {d: len(cs) for d, cs in cands.items()}
    log_p = sel_dir / "wiki_selection_log.csv"
    cols = ["time", "domain", "order", "title", "path", "source_id", "result", "rights_status", "reason"]
    done_titles = {r["title"] for r in csv.DictReader(open(log_p, encoding="utf-8"))} if log_p.exists() else set()
    summary = {}
    for domain, cs in cands.items():
        spec = plan["domains"][domain]
        m = mgr.manifest()
        approved = sum(1 for r in m.values() if r["category"] == "external" and r["domain"] == domain
                       and r["rights_status"] == "approved" and r["ingestion_status"] != "removed")
        tried = sum(1 for c in cs if c["title"] in done_titles)
        for i, c in enumerate(cs):
            if approved >= spec["quota"] or tried >= spec["max_attempts"]:
                break
            if c["title"] in done_titles:
                continue
            basis = (f"분야 목록 기반 선정: {c['seed']} (rev {c['seed_rev']}) > {c['path']} — 평가 문항과 무관한 "
                     "위키백과 편집자 정리 목록")
            try:
                sid, msg = mgr.add_wiki(c["title"], domain, basis)
            except SystemExit:
                raise
            except Exception as e:                               # 네트워크 오류 등: 기록하고 다음 후보로
                sid, msg = "", f"error: {e!r}"
            row = mgr.manifest().get(sid, {}) if sid else {}
            if row.get("rights_status") == "approved" and not msg.startswith("duplicate"):
                approved += 1
            tried += 1
            done_titles.add(c["title"])
            new = not log_p.exists()
            with open(log_p, "a", newline="", encoding="utf-8") as f:
                w = csv.DictWriter(f, fieldnames=cols)
                if new:
                    w.writeheader()
                w.writerow({"time": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "domain": domain, "order": i + 1,
                            "title": c["title"], "path": c["path"], "source_id": sid, "result": msg,
                            "rights_status": row.get("rights_status", ""), "reason": row.get("rights_basis", "")[:300]})
            log(f"[{domain}] {approved}/{spec['quota']} 승인 · 시도 {tried}/{spec['max_attempts']} · {c['title']} → {msg}")
            time.sleep(mgr.cfg.get("request_interval_s", 1.0))
        summary[domain] = {"approved": approved, "tried": tried, "candidates": len(cs)}
    mgr.write_generated()
    mgr.log("build_wiki", "", details=json.dumps(summary, ensure_ascii=False))
    return summary
