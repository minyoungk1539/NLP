"""agg.json → 표 HTML 조각을 만들어 template.html의 {{KEY}} 자리에 넣고 report_final.html을 쓴다."""
import json
import sys

A = json.load(open("ys/final/agg.json", encoding="utf-8"))
ORDER = ["llm_only", "rag_baseline", "ys_repro", "ys_noctx_fx", "ys_noctx_sc_fx", "ys_sc_perm_fx"]
LABEL = {
    "llm_only": ("LLM only", "검색 없음 · reasoning none · 1회"),
    "rag_baseline": ("Baseline RAG", "모든 문항에 학칙 Top5 · none · 1회"),
    "ys_repro": ("윤서 원본", "ys_repro"),
    "ys_noctx_fx": ("MMLU 검색 제거, 1회 풀이", "ys_noctx_fx"),
    "ys_noctx_sc_fx": ("최종: 검색 제거 + 적응형 다수결", "ys_noctx_sc_fx"),
    "ys_sc_perm_fx": ("선택안: + 선택지 순서 바꾸기", "ys_sc_perm_fx"),
}
ROWCLS = {"ys_repro": "base", "ys_noctx_sc_fx": "pick"}
SUBJ = [("LAW", "법"), ("PSY", "심리"), ("BUS", "경영"), ("PHI", "철학"), ("HIS", "역사")]
SETS = [("big", "big 500"), ("hold", "holdout 150"), ("big2", "big2 500 (새 표본)"), ("lock", "잠근 300")]


def name_cell(p):
    a, b = LABEL[p]
    return f'<td class="text"><b>{a}</b><br><span class="meta">{b}</span></td>' if ROWCLS.get(p) == "pick" else \
        f'<td class="text">{a}<br><span class="meta">{b}</span></td>'


def v(p, s, k):
    c = A.get(p, {}).get(s, {}).get(k)
    return c[0] if c else None


def cell(x, best=None):
    if x is None:
        return '<td class="num">–</td>'
    b = ' style="font-weight:600"' if best is not None and abs(x - best) < 1e-9 else ""
    return f'<td class="num"{b}>{x:.1f}</td>'


def tr(p, cells):
    cls = f' class="{ROWCLS[p]}"' if p in ROWCLS else ""
    return f"<tr{cls}>{name_cell(p)}{''.join(cells)}</tr>"


def table(head, rows):
    return ('<table><thead><tr>' + "".join(f"<th{' class=\"text\"' if i == 0 else ''}>{h}</th>" for i, h in enumerate(head))
            + "</tr></thead><tbody>" + "".join(rows) + "</tbody></table>")


def best_of(fn, ps):
    xs = [fn(p) for p in ps if fn(p) is not None]
    return max(xs) if xs else None


out = {}
# 1) 주어진 데이터셋
keys = [("off", "전체"), ("off_ewha", "학칙"), ("off_mmlu", "MMLU"), ("ALL", "전체"), ("ewha", "학칙"), ("mmlu", "MMLU")]
rows = []
for p in ORDER:
    cs = [cell(v(p, "given", k), best_of(lambda q: v(q, "given", k), ORDER)) for k, _ in keys]
    g = A.get(p, {}).get("given", {})
    cs.append(f'<td class="num">{g.get("calls", 0):.2f}</td>' if g else '<td class="num">–</td>')
    runs = ", ".join(f"{x:.1f}" for x in g.get("run_acc", []))
    cs.append(f'<td class="num meta">{runs}</td>')
    rows.append(tr(p, cs))
out["T_GIVEN"] = table(["파이프라인", "공식 25 전체", "학칙 12", "MMLU 13", "dev 135 전체", "학칙 47", "MMLU 88", "평균 호출", "실행별 (135)"], rows)

rows = []
for p in ORDER:
    rows.append(tr(p, [cell(v(p, "given", s), best_of(lambda q: v(q, "given", s), ORDER)) for s, _ in SUBJ]
                + [cell(v(p, "given", "mmlu"), best_of(lambda q: v(q, "given", "mmlu"), ORDER))]))
ns = [A["ys_repro"]["given"][s][1] for s, _ in SUBJ] if "given" in A.get("ys_repro", {}) else ["?"] * 5
out["T_GIVEN_SUBJ"] = table(["파이프라인"] + [f"{k} ({n})" for (_, k), n in zip(SUBJ, ns)] + ["MMLU 88"], rows)


# 2) MMLU-Pro 추가 데이터셋
def pooled(p, k="ALL"):
    c = n = 0
    for s, _ in SETS:
        x = A.get(p, {}).get(s, {}).get(k)
        if not x:
            return None
        c += x[0] * x[1]; n += x[1]
    return c / n if n else None


rows = []
for p in ORDER:
    cs = [cell(v(p, s, "ALL"), best_of(lambda q: v(q, s, "ALL"), ORDER)) for s, _ in SETS]
    cs.append(cell(pooled(p), best_of(pooled, ORDER)))
    calls = [A[p][s]["calls"] for s, _ in SETS if s in A.get(p, {})]
    cs.append(f'<td class="num">{sum(calls) / len(calls):.2f}</td>' if calls else '<td class="num">–</td>')
    rr = "/".join(str(A[p][s]["runs"]) if s in A.get(p, {}) else "0" for s, _ in SETS)
    cs.append(f'<td class="num meta">{rr}</td>')
    rows.append(tr(p, cs))
out["T_SETS"] = table(["파이프라인"] + [h for _, h in SETS] + ["합계 1,450", "평균 호출", "실행 수"], rows)

# 3) 과목별 (추가 데이터셋 합계, 잠근 300)
rows = []
for p in ORDER:
    rows.append(tr(p, [cell(pooled(p, s), best_of(lambda q: pooled(q, s), ORDER)) for s, _ in SUBJ]
                + [cell(pooled(p), best_of(pooled, ORDER))]))
out["T_SUBJ_POOL"] = table(["파이프라인"] + [f"{k} (290)" for _, k in SUBJ] + ["전체"], rows)
rows = []
for p in ORDER:
    rows.append(tr(p, [cell(v(p, "lock", s), best_of(lambda q: v(q, "lock", s), ORDER)) for s, _ in SUBJ]
                + [cell(v(p, "lock", "ALL"), best_of(lambda q: v(q, "lock", "ALL"), ORDER))]))
out["T_SUBJ_LOCK"] = table(["파이프라인"] + [f"{k} (60)" for _, k in SUBJ] + ["전체"], rows)


# 요약 숫자
def f(x):
    return f"{x:.1f}" if x is not None else "?"


out.update({
    "N_OFF_FINAL": f(v("ys_noctx_sc_fx", "given", "off")), "N_OFF_REPRO": f(v("ys_repro", "given", "off")),
    "N_OFF_LLM": f(v("llm_only", "given", "off")), "N_OFF_RAG": f(v("rag_baseline", "given", "off")),
    "N_DEV_FINAL": f(v("ys_noctx_sc_fx", "given", "ALL")), "N_DEV_REPRO": f(v("ys_repro", "given", "ALL")),
    "N_DEV_LLM": f(v("llm_only", "given", "ALL")), "N_DEV_RAG": f(v("rag_baseline", "given", "ALL")),
    "N_POOL_FINAL": f(pooled("ys_noctx_sc_fx")), "N_POOL_REPRO": f(pooled("ys_repro")),
    "N_POOL_LLM": f(pooled("llm_only")), "N_POOL_RAG": f(pooled("rag_baseline")),
    "N_LOCK_FINAL": f(v("ys_noctx_sc_fx", "lock", "ALL")), "N_LOCK_REPRO": f(v("ys_repro", "lock", "ALL")),
    "N_LOCK_LLM": f(v("llm_only", "lock", "ALL")), "N_LOCK_RAG": f(v("rag_baseline", "lock", "ALL")),
    "N_EWHA_FINAL": f(v("ys_noctx_sc_fx", "given", "ewha")),
})
t = open("ys/final/template.html", encoding="utf-8").read()
for k, x in out.items():
    t = t.replace("{{" + k + "}}", x)
left = [s for s in t.split("{{")[1:]]
if left:
    print("UNFILLED:", [s.split("}}")[0] for s in left]); sys.exit(1)
open("ys/final/report_final.html", "w", encoding="utf-8").write(t)
print({k: x for k, x in out.items() if k.startswith("N_")})
