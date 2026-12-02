"""PoT 단독 실행: 숫자 선택지 문항에 대해 (기존 ys_repro 실행의 검색 청크를 그대로 써서) 코드 작성 → 실행 → 선택지 매핑.
python ys/big/pot_probe.py <csv> <ys_repro run dir> <out.json> [effort]"""
import json, sys
from concurrent.futures import ThreadPoolExecutor
sys.path.insert(0, ".")
import openai.resources.chat  # noqa
from rag.llm import UpstageChat
from rag.parser import load_questions
from rag.pot import is_numeric_question, extract_code, run_code, match_option
from rag.pipelines.ys import POT_SYSTEM, POT_TASK, ext_context, GEN

csv, rdir, outp = sys.argv[1:4]
effort = sys.argv[4] if len(sys.argv) > 4 else "low"
qs = [q for q in load_questions(csv) if q.options and is_numeric_question(q.options)]
chunks = {}
for l in open("index/ext_v1/chunks.jsonl", encoding="utf-8"):
    c = json.loads(l); chunks[c["id"]] = c
ret = {}
for l in open(f"runs/{rdir}/results.jsonl", encoding="utf-8"):
    r = json.loads(l); ret[r["question_id"]] = (r.get("info") or {}).get("ext_retrieved") or []
ch = UpstageChat()
def job(q):
    ps = [chunks[i] for i in ret.get(q.qid, []) if i in chunks]
    user = f"Context:\n{ext_context(ps)}\n\nQuestion:\n{q.render()}\n\n" + POT_TASK
    for _ in range(3):
        try:
            t, _, ex_ = ch.complete([{"role": "system", "content": POT_SYSTEM}, {"role": "user", "content": user}],
                                    reasoning_effort=effort, **GEN)
            fin = (ex_ or {}).get("finish_reason")
            break
        except Exception as e:
            t, fin = None, str(e)
    code = extract_code(t)
    out = run_code(code) if code else None
    letter, err = match_option(out, q.options) if out else (None, None)
    return q.qid, {"gold": q.gold, "letter": letter, "err": err, "code": bool(code), "ran": out is not None,
                   "stdout": (out or "")[-120:], "fin": fin}
with ThreadPoolExecutor(6) as ex:
    res = dict(ex.map(job, qs))
json.dump(res, open(outp, "w", encoding="utf-8"), indent=1)
n = len(res); m = sum(v["letter"] is not None for v in res.values()); ok = sum(v["letter"] == v["gold"] for v in res.values())
print(f"numeric {n}, mapped {m}, correct-when-mapped {ok}/{m}, code {sum(v['code'] for v in res.values())}, ran {sum(v['ran'] for v in res.values())}")
