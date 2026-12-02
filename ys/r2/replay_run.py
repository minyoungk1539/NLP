"""기존 실행의 호출 기록을 재사용하는 run.py 래퍼.

python ys/r2/replay_run.py <source run dir name> <run.py 인자...>

메시지·파라미터가 완전히 같은 호출은 source 실행의 기록(본문·추론·finish_reason)을 그대로 돌려주고,
기록에 없는 호출만 실제 API로 보낸다. 같은 메시지가 여러 번 기록돼 있으면(t=0 두 표) 기록 순서대로 하나씩 쓴다.
파이프라인 코드·호출 한도(QuestionSession)는 run.py와 똑같이 돌기 때문에, 앞부분이 같은 변형을
'그 실행에서 세 번째 호출만 바꿨다면'으로 정확히 평가한다.
"""
import collections
import json
import sys
import threading

sys.path.insert(0, ".")
import openai.resources.chat  # noqa: F401
import openai.resources.embeddings  # noqa: F401
import run  # noqa: E402
from rag.llm import UpstageChat  # noqa: E402


def key(messages, params):
    return json.dumps([messages, params], sort_keys=True, ensure_ascii=False)


src = sys.argv[1]
cache = collections.defaultdict(collections.deque)
with open(f"runs/{src}/calls.jsonl", encoding="utf-8") as f:
    for line in f:
        c = json.loads(line)
        if c.get("error") is None and c.get("output") is not None:
            cache[key(c["messages"], c["params"])].append(c)


class Replay:
    def __init__(self):
        self.real = UpstageChat()
        self.lock = threading.Lock()
        self.hit = self.miss = 0

    def complete(self, messages, **params):
        k = key(messages, params)
        with self.lock:
            c = cache[k].popleft() if cache.get(k) else None
            if c:
                self.hit += 1
            else:
                self.miss += 1
        if c:
            return c["output"], c["usage"], {"reasoning": c.get("reasoning"), "finish_reason": c.get("finish_reason")}
        return self.real.complete(messages, **params)


B = Replay()
run.make_backend = lambda mock=False: B
rc = run.main(sys.argv[2:])
print(f"[replay] source={src} hit={B.hit} miss(api)={B.miss}")
sys.exit(rc)
