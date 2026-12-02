"""틀린 문항 오류 유형 판정 (분석용, 정답을 알려 준 판정): python ys/big/err_judge.py <csv> <run dir> <out.json>
noctx 실행 dir를 4번째 인자로 주면 '검색 없이도 맞힘' 여부를 함께 기록."""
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
res = {}
for l in open(f"runs/{rdir}/results.jsonl", encoding="utf-8"):
    r = json.loads(l)
    if r["question_id"] in qs:
        res[r["question_id"]] = r
calls = collections.defaultdict(list)
for l in open(f"runs/{rdir}/calls.jsonl", encoding="utf-8"):
    c = json.loads(l); calls[c["question_id"]].append(c)
wrong = [q for q, r in res.items() if not r["correct"]]
ch = UpstageChat()
P = """You are auditing why an AI model answered a multiple-choice question wrongly. You are given the retrieved passages the model saw, the question, the official correct answer, the model's answer, and the end of the model's reasoning.

Passages:
{ctx}

Question:
{q}

Official correct answer: ({g})
Model's answer: ({p})
Model's reasoning (last part{trunc}):
{rsn}

Classify the MAIN cause of the error into exactly one category:
KNOWLEDGE - the model lacked or misremembered a fact, rule, definition or doctrine that decides the question.
MISREAD - the model misunderstood what was asked (e.g. missed NOT/EXCEPT, wrong party/time/condition, answered a different question).
CALC - a calculation, formula or unit error in a quantitative question.
NEAR_MISS - the model's option is partly right or defensible, but the official answer is the more precise/standard textbook answer.
CONTEXT_MISLED - the passages pointed the model toward the wrong option or it over-relied on a loosely related passage.
INDECISION - the model narrowed to options including the correct one but could not decide and ended up with the wrong one (often when the reasoning was cut off).
GOLD_DOUBTFUL - the official answer itself looks wrong, or the question is ambiguous/flawed so that the model's answer is at least as good.

Reply with two short sentences of justification, then a final line: CAUSE: <CATEGORY>"""
def job(qid):
    q, r = qs[qid], res[qid]
    ids = (r.get("info") or {}).get("ext_retrieved") or []
    ctx = "\n\n".join(f"[{i+1}] {chunks[c]['title']}\n{chunks[c]['text'][:900]}" for i, c in enumerate(ids) if c in chunks) or "(none)"
    cs = [c for c in calls[qid] if c["tag"].startswith("answer")]
    rsn = ((cs[0].get("reasoning") or "") if cs else "")
    trunc = cs[0].get("finish_reason") == "length" if cs else False
    out = "\n".join((c.get("output") or "") for c in cs)
    text = (rsn[-3500:] + "\n[visible reply]\n" + out[-800:]).strip()
    u = P.format(ctx=ctx, q=q.render(), g=q.gold, p=r["pred"], rsn=text, trunc=", reasoning was cut off at the token limit" if trunc else "")
    for _ in range(3):
        try:
            t, _, _ = ch.complete([{"role": "user", "content": u}], reasoning_effort="none", max_tokens=700, temperature=0)
            m = re.findall(r"CAUSE:\s*([A-Z_]+)", t or "")
            if m:
                return qid, {"cause": m[-1], "why": (t or "")[:400], "trunc": trunc}
        except Exception:
            pass
    return qid, {"cause": "?", "why": "", "trunc": trunc}
with ThreadPoolExecutor(8) as ex:
    out = dict(ex.map(job, wrong))
json.dump(out, open(outp, "w", encoding="utf-8"), indent=1, ensure_ascii=False)
c = collections.Counter(v["cause"] for v in out.values())
print(len(out), c.most_common())
for s in ["LAW", "PSY", "BUS", "PHI", "HIS"]:
    print(s, collections.Counter(v["cause"] for k, v in out.items() if k[2:5] == s).most_common())
