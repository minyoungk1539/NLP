"""gen_wiki_v2 실행의 위키백과 구절 유사도 분포 (WIKI_MIN_SIM 기준값 정하기용).

    python scripts/wiki_sim_dist.py runs/<폴더>                       # 후보 0.25 0.30 0.35 0.40 0.45
    python scripts/wiki_sim_dist.py runs/<폴더> 0.30 0.35 0.40 0.45   # 후보 직접 지정

기준값·제목 필터·상위 N개에 걸려 버린 구절도 pred.info["wiki_passages"]에 유사도가 남으므로,
한 번 실행으로 다른 기준값이면 구절이 몇 개 남았을지 볼 수 있다 (정답률은 다시 실행해야 안다).
분포·후보 기준값 집계는 제목 필터에 걸린 구절을 뺀 나머지로 한다.
"""
import json
import sys
from collections import Counter

run = sys.argv[1]
cands = [float(x) for x in sys.argv[2:]] or [0.25, 0.30, 0.35, 0.40, 0.45]
rows = [json.loads(l) for l in open(f"{run}/results.jsonl", encoding="utf-8")]
rows = [r for r in rows if r["info"].get("route") == "general"]


def passages(r, include_title=False):
    return [p for p in r["info"].get("wiki_passages", []) if include_title or p.get("drop") != "title"]


all_ps = [(r, p) for r in rows for p in passages(r, include_title=True)]
ps = [(r, p) for r in rows for p in passages(r)]
sims = sorted(p["sim"] for _, p in ps)
info0 = rows[0]["info"] if rows else {}
thr, top_n = info0.get("wiki_min_sim"), info0.get("wiki_top_n")
print(f"일반 경로 {len(rows)}문항, 가져온 구절 {len(all_ps)}개, 이 실행의 기준값 {thr}, 상위 N {top_n}")
print("구절 없이 푼 이유:", dict(Counter(r["info"].get("wiki_skip") or "구절 붙음" for r in rows)))
print("구절별 처리:", dict(Counter(p.get("drop") or "넣음" for _, p in all_ps)))
titled = [p for _, p in all_ps if p.get("drop") == "title"]
if titled:
    print(f"제목 필터로 버린 구절 {len(titled)}개:", ", ".join(f"{p['title']}({p['sim']:.2f})" for p in titled))
if not sims:
    sys.exit()

q = lambda f: sims[min(len(sims) - 1, int(f * len(sims)))]
print(f"\n유사도 (제목 필터 제외 {len(sims)}개) min {sims[0]:.3f} / 25% {q(.25):.3f} / 중앙 {q(.5):.3f} "
      f"/ 75% {q(.75):.3f} / max {sims[-1]:.3f}")
print("히스토그램 (0.05 단위)")
for b in range(int(sims[0] * 20), int(sims[-1] * 20) + 1):
    n = sum(b / 20 <= s < (b + 1) / 20 for s in sims)
    print(f"  {b/20:.2f}–{(b+1)/20:.2f} {n:4d} {'#' * n}")

print(f"\n기준값 후보별: 넣을 구절 / 구절이 하나라도 붙는 문항 (상위 N={top_n} 적용, "
      "이 실행에서 실제로 넣은 건 위 기준값 기준)")
for t in cands:
    per_q = [sum(p["sim"] >= t for p in passages(r)) for r in rows]
    if top_n:
        per_q = [min(n, top_n) for n in per_q]
    print(f"  {t:.2f}: 구절 {sum(per_q)}, 문항 {sum(n > 0 for n in per_q)}/{len(rows)}")

print("\n문항별 최고 유사도 구간별 정답률 (제목 필터 제외)")
for a, b in [(0, .30), (.30, .35), (.35, .40), (.40, .45), (.45, 1.01)]:
    g = [r for r in rows if passages(r) and a <= max(p["sim"] for p in passages(r)) < b]
    if g:
        print(f"  {a:.2f}–{b:.2f}: {sum(r['correct'] for r in g)}/{len(g)}")

if thr is not None:
    w = 0.05
    print(f"\n기준값 ±{w} 근처 구절 (제목으로 관련 여부를 직접 확인)")
    for r, p in sorted(ps, key=lambda x: x[1]["sim"]):
        if abs(p["sim"] - thr) <= w:
            print(f"  {p['sim']:.3f} {p.get('drop') or 'keep':15s} {r['question_id']:12s} {p['title']:40s} "
                  f"| {r['question'][:60]!r}")
