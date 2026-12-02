"""실행의 검색 청크(ext_retrieved)를 정답 기준 DIRECT/PARTIAL/NONE으로 판정 (분석용). python ys/big/rel_judge.py csv run out.json"""
import json, sys, re, collections
from concurrent.futures import ThreadPoolExecutor
sys.path.insert(0, ".")
import openai.resources.chat  # noqa
from rag.llm import UpstageChat
from rag.parser import load_questions
csv, rdir, outp = sys.argv[1:4]
qs = {q.qid: q for q in load_questions(csv)}
chunks = {}
for l in open("index/ext_v1/chunks.jsonl", encoding="utf-8"):
    c = json.loads(l); chunks[c["id"]] = c
ret = {}
for l in open(f"runs/{rdir}/results.jsonl", encoding="utf-8"):
    r = json.loads(l); ret[r["question_id"]] = (r.get("info") or {}).get("ext_retrieved") or []
ch = UpstageChat()
P = ("Below are retrieved passages and a multiple-choice question whose correct answer is given.\n\n{u}\n\nCorrect answer: ({g})\n\n"
     "Do the passages contain the specific fact, rule or concept needed to tell that ({g}) is correct and the other options are not?\n"
     "DIRECT = the passages state the decisive fact/rule. PARTIAL = related background only, the decisive point is missing. "
     "NONE = unrelated to what the question tests.\nReply with one short sentence, then a final line: LABEL: DIRECT|PARTIAL|NONE")
def job(qid):
    q = qs[qid]
    ctx = "\n\n".join(f"[{i+1}] {chunks[c]['title']}\n{chunks[c]['text']}" for i, c in enumerate(ret[qid]) if c in chunks)
    u = f"Context:\n{ctx}\n\nQuestion:\n{q.render()}"
    for _ in range(3):
        try:
            t, _, _ = ch.complete([{"role": "user", "content": P.format(u=u, g=q.gold)}], reasoning_effort="none", max_tokens=400, temperature=0)
            m = re.findall(r"LABEL:\s*(DIRECT|PARTIAL|NONE)", t or "")
            return qid, (m[-1] if m else "?")
        except Exception:
            pass
    return qid, "?"
with ThreadPoolExecutor(6) as ex:
    out = dict(ex.map(job, [q for q in qs if q in ret]))
json.dump(out, open(outp, "w", encoding="utf-8"))
print(collections.Counter(out.values()))
