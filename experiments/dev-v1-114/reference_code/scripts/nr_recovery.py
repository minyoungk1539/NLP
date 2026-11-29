"""Reasoning Recovery 실험: NR 실행(1회차)에서 답 추출에 실패한 문항만 이전 reasoning을 넘겨 이어 풀게 한다.

    python scripts/nr_recovery.py --nr-run runs/<nr_low_run> --effort low --name rr_low --workers 2

규칙 (사용자 지시 2026-11-26)
- 1회차 = 기존 NR 실행 결과 재사용(기본) 또는 --fresh로 135문항 모두 새로 호출(같은 입력·같은 reasoning_effort).
  유효한 답(선택지 범위 안 글자)이 나온 문항은 거기서 끝낸다.
- 추출 실패(응답 없음·태그 없음·API 오류) 문항만 2회차부터 호출. 유효한 답이 나오면 즉시 종료.
- 2~4회차: 원래 system + 원래 user(같은 질문·검색 Context) 뒤에 직전 호출의 reasoning(과 일반 응답이 있으면 그것도)을
  '검증되지 않은 중간 결과'로 붙이고, 처음부터 같은 풀이를 반복하지 말고 이어서 끝내라고 지시. reasoning_effort는 기존 값 유지.
- 5회차: reasoning_effort="none", 이전 풀이를 바탕으로 유효한 선택지 하나를 반드시 출력하라고 지시.
- 문항당 LLM 호출은 1회차 포함 최대 5회(QuestionSession max_calls: --fresh 5, 재사용 4), 호출당 max_tokens 4096, temperature 0,
  SDK 재시도 없음. 답 추출은 Baseline과 같은 rag.answer.extract_letter.
- --length-only (2026-11-26 사용자 지시): 1회차·2~4회차 모두 토큰 한도(finish_reason=length)로 끊긴 경우에만 다음 회차로 간다.
  한도 전에 끝났는데 답이 없거나 API 오류면 그 자리에서 실패로 확정한다.
- 직전 호출이 API 오류로 reasoning이 없으면, 그 앞에서 마지막으로 받은 reasoning을 쓴다(없으면 '없음'으로 표시).
결과: runs/<시각>_rr_<이름>/ (calls.jsonl에 1회차 포함 모든 호출의 입력·reasoning·응답·usage)
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import json
import sys
import time
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from rag import config  # noqa: E402
from rag.answer import extract_letter  # noqa: E402
from rag.llm import QuestionSession, audit_scope, http_audit, make_backend  # noqa: E402
from rag.parser import load_questions  # noqa: E402
from rag.safe_log import scrub  # noqa: E402

CONTINUE = (
    "\n\n---\n"
    "PREVIOUS ATTEMPT (unverified intermediate result)\n"
    "A previous attempt at this question stopped before giving a valid final answer. Its reasoning is below. "
    "Treat it as an unverified draft that may contain errors.\n"
    "<previous_reasoning>\n{prev}\n</previous_reasoning>\n"
    "{prev_resp}"
    "\nInstructions: Do NOT restart and repeat the same derivation from the beginning. Briefly check the key steps of the "
    "previous reasoning, continue from where it stopped, and finish efficiently. Then give your final choice in the required "
    "format.\n\n{letters}"
)
FORCE = (
    "\n\n---\n"
    "PREVIOUS ATTEMPTS (unverified intermediate result)\n"
    "Previous attempts at this question stopped before giving a valid final answer. The latest reasoning is below. "
    "Treat it as an unverified draft that may contain errors.\n"
    "<previous_reasoning>\n{prev}\n</previous_reasoning>\n"
    "{prev_resp}"
    "\nInstructions: This is the final attempt. Based on the previous reasoning, you MUST now choose exactly one of the valid "
    "options. Do not restart the derivation. State your choice in one or two sentences and end with the required "
    "[ANSWER]: (X) line, where X is one of the valid letters.\n\n{letters}"
)

# 실험 A1 (2026-11-26 사용자 지시): continue_template에서 '미검증 초안' 표현과 재검토 지시만 빼고 아래 지시로 바꾼다.
# 질문·검색 문서·선택지(원래 user 메시지), <previous_reasoning> 태그, 이전 응답 전달, 답 형식(system OUTPUT_RULE·Valid letters)은 그대로.
CONTINUE_V2 = (
    "\n\n---\n"
    "PREVIOUS ATTEMPT\n"
    "<previous_reasoning>\n{prev}\n</previous_reasoning>\n"
    "{prev_resp}"
    "\nThe previous reasoning was interrupted by the token limit.\n\n"
    "Continue from the point where it stopped.\n"
    "Do not restart or repeat completed reasoning steps.\n"
    "If the previous reasoning already supports a final answer, provide that answer immediately.\n\n"
    "Only perform additional reasoning if an unresolved step is necessary to determine the answer.\n\n"
    "Give your final choice in the required format.\n\n{letters}"
)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--nr-run", required=True)
    ap.add_argument("--effort", required=True, choices=["low", "medium"])
    ap.add_argument("--name", required=True)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--mock", action="store_true", help="배관 시험 (API 없음)")
    ap.add_argument("--ids", default=None)
    ap.add_argument("--length-only", action="store_true",
                    help="토큰 한도(finish_reason=length)로 끊긴 호출만 다음 회차로 이어 간다. 한도 전에 끝났는데 답이 없거나 API 오류면 바로 실패")
    ap.add_argument("--mode", choices=["recover", "early_force"], default="recover",
                    help="early_force(실험 B): 2회차에 바로 FORCE 템플릿·reasoning_effort none으로 1회만 추가 호출")
    ap.add_argument("--continue-variant", choices=["v1", "v2"], default="v1", help="v2(실험 A1): CONTINUE_V2 사용")
    ap.add_argument("--fresh", action="store_true",
                    help="1회차도 새로 호출 (입력 = NR 실행 messages = Baseline 입력과 동일). 없으면 NR 결과를 1회차로 재사용")
    a = ap.parse_args()

    nr = ROOT / a.nr_run
    ncfg = json.loads((nr / "config.json").read_text(encoding="utf-8"))
    if ncfg["gen_params"].get("reasoning_effort") != a.effort:
        raise SystemExit("NR 실행의 reasoning_effort와 --effort가 다르다")
    qs = load_questions(ROOT / ncfg["dataset"]["file"])
    if a.ids:
        qs = [q for q in qs if q.qid in set(a.ids.split(","))]
    r1 = {json.loads(l)["question_id"]: json.loads(l) for l in (nr / "results.jsonl").read_text(encoding="utf-8").splitlines()}
    c1 = {json.loads(l)["question_id"]: json.loads(l) for l in (nr / "calls.jsonl").read_text(encoding="utf-8").splitlines()}
    backend = make_backend(a.mock)
    base = dict(config.DEFAULT_GEN_PARAMS)          # temperature 0, max_tokens 4096

    def solve(q):
        orig = c1[q.qid]["messages"]
        errors = []
        if a.fresh:                                   # 1회차 새로 호출 (같은 입력, 같은 reasoning_effort)
            session = QuestionSession(backend, q.qid, max_calls=config.MAX_CALLS_PER_QUESTION,
                                      defaults={**base, "reasoning_effort": a.effort})
            with audit_scope(f"{q.qid}#rr"):
                try:
                    out1 = session.chat(orig, tag="answer_r1")
                except Exception as e:
                    out1 = None
                    errors.append({"round": 1, "error": scrub(f"{type(e).__name__}: {e}\n{traceback.format_exc(limit=1)}")})
            first = session.records[-1].to_dict() if session.records else {}
            calls = [dict(first, round=1)]
            l1, m1 = extract_letter(out1, q.letters) if out1 is not None else (None, "api_error")
            l1 = l1 if l1 in q.letters else None
            if l1:
                audit = http_audit(f"{q.qid}#rr")
                return {"question_id": q.qid, "gold": q.gold, "pred": l1, "correct": l1 == q.gold, "answered_round": 1,
                        "extract_method": m1, "n_calls": session.calls_used, "reached_round5": False, "final_failed": False,
                        "errors": errors, "http_ok_recovery": audit["ok"], "http_failed_recovery": audit["failed"]}, calls
        else:
            first = c1[q.qid]
            calls = [dict(first, round=1, reused_from=str(nr.relative_to(ROOT)))]
            x = r1[q.qid]
            if x["pred"]:                             # 1회차에서 유효한 답 → 그대로
                return {"question_id": q.qid, "gold": q.gold, "pred": x["pred"], "correct": x["pred"] == q.gold,
                        "answered_round": 1, "extract_method": x["extract_method"], "n_calls": 1, "reached_round5": False,
                        "final_failed": False, "errors": []}, calls
            session = QuestionSession(backend, q.qid, max_calls=config.MAX_CALLS_PER_QUESTION - 1,
                                      defaults={**base, "reasoning_effort": a.effort})
            if x.get("api_error"):
                errors.append({"round": 1, "error": x["api_error"].splitlines()[0]})
        if a.length_only and first.get("finish_reason") != "length":   # 한도 전에 끝난 실패·API 오류 → 이어 풀기 없이 실패
            return {"question_id": q.qid, "gold": q.gold, "pred": None, "correct": False, "answered_round": None,
                    "extract_method": "none", "n_calls": session.calls_used if a.fresh else 1, "reached_round5": False,
                    "final_failed": True, "errors": errors,
                    "stop_reason": f"r1 finish_reason={first.get('finish_reason') or ('API 오류' if errors else 'API 미반환')} (한도 미도달 → 실패 처리)"}, calls
        prev_reason, prev_resp = first.get("reasoning"), first.get("output")
        letter, method, rnd, stop = None, "none", 1, ""
        with audit_scope(f"{q.qid}#rr"):
            cont = CONTINUE_V2 if a.continue_variant == "v2" else CONTINUE
            for rnd in ([2] if a.mode == "early_force" else range(2, 6)):
                forced = rnd == 5 or a.mode == "early_force"
                tpl = FORCE if forced else cont
                pr = (f"<previous_visible_response>\n{prev_resp}\n</previous_visible_response>\n" if (prev_resp or "").strip() else "")
                user = orig[1]["content"] + tpl.format(prev=prev_reason if prev_reason else "(none — the previous call returned no reasoning)",
                                                       prev_resp=pr, letters="Valid letters: " + ", ".join(q.letters))
                msgs = [orig[0], {"role": "user", "content": user}]
                params = {"reasoning_effort": "none"} if forced else {}
                try:
                    out = session.chat(msgs, tag=f"recovery_r{rnd}", **params)
                except Exception as e:
                    errors.append({"round": rnd, "error": scrub(f"{type(e).__name__}: {e}\n{traceback.format_exc(limit=1)}")})
                    rec = session.records[-1].to_dict() if session.records else {}
                    calls.append(dict(rec, round=rnd))
                    if a.length_only:
                        stop = f"r{rnd} API 오류 → 실패 처리"
                        break
                    continue
                rec = session.records[-1].to_dict()
                calls.append(dict(rec, round=rnd))
                letter, method = extract_letter(out, q.letters)
                letter = letter if letter in q.letters else None
                if letter:
                    break
                if a.length_only and rec.get("finish_reason") != "length":
                    stop = f"r{rnd} finish_reason={rec.get('finish_reason')} (한도 미도달) → 실패 처리"
                    break
                if rec.get("reasoning"):
                    prev_reason = rec["reasoning"]
                prev_resp = out
        audit = http_audit(f"{q.qid}#rr")
        n = session.calls_used if a.fresh else 1 + session.calls_used
        return {"question_id": q.qid, "gold": q.gold, "pred": letter, "correct": letter == q.gold,
                "answered_round": rnd if letter else None, "extract_method": method, "n_calls": n,
                "reached_round5": n >= 5, "final_failed": letter is None, "errors": errors,
                "stop_reason": stop if not letter else "",
                "http_ok_recovery": audit["ok"], "http_failed_recovery": audit["failed"]}, calls

    stamp = time.strftime("%Y%m%d-%H%M%S")
    rd = config.RUNS_DIR / f"{stamp}_{'ef' if a.mode == 'early_force' else 'rr'}_{a.name}{'_lenonly' if a.length_only else ''}{'_fresh' if a.fresh else ''}{'_mock' if a.mock else ''}"
    rd.mkdir(parents=True)
    t0 = time.time()
    results, allcalls = [None] * len(qs), [None] * len(qs)
    todo = [i for i, q in enumerate(qs)]
    with cf.ThreadPoolExecutor(max_workers=a.workers) as ex:
        futs = {ex.submit(solve, qs[i]): i for i in todo}
        done = 0
        for f in cf.as_completed(futs):
            i = futs[f]
            results[i], allcalls[i] = f.result()
            done += 1
            r = results[i]
            if r["n_calls"] > 1 or a.fresh:
                print(f"[{done}/{len(qs)}] {r['question_id']} calls={r['n_calls']} round={r['answered_round']} pred={r['pred']} "
                      f"{'✓' if r['correct'] else '✗'}" + (f" errors={len(r['errors'])}" if r["errors"] else ""), flush=True)
    wall = round(time.time() - t0, 1)
    with open(rd / "results.jsonl", "w", encoding="utf-8") as f:
        for r in results:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    with open(rd / "calls.jsonl", "w", encoding="utf-8") as f:
        for cs in allcalls:
            for c in cs:
                f.write(json.dumps(c, ensure_ascii=False, default=str) + "\n")
    (rd / "config.json").write_text(json.dumps({
        "experiment": ("Early Forced Answer (실험 B)" if a.mode == "early_force" else f"Reasoning Recovery continue={a.continue_variant}") + f" (effort={a.effort})", "nr_run": str(nr.relative_to(ROOT)),
        "round1": "새로 호출 (입력 = NR 실행 messages = Baseline 입력)" if a.fresh else "NR 실행 결과 재사용", "rounds_2_4": {**base, "reasoning_effort": a.effort}, "round_5": {**base, "reasoning_effort": "none"},
        "max_calls_per_question": config.MAX_CALLS_PER_QUESTION,
        "length_only": a.length_only, "mode": a.mode, "continue_variant": a.continue_variant,
        "continue_template": (CONTINUE_V2 if a.continue_variant == "v2" else CONTINUE) if a.mode == "recover" else None, "force_template": FORCE,
        "dataset": ncfg["dataset"], "corpus": ncfg["corpus"], "workers": a.workers, "wall_time_s": wall, "mock": a.mock,
        "n_questions": len(qs)}, ensure_ascii=False, indent=1), encoding="utf-8")
    nre = sum(1 for r in results if r["n_calls"] > 1)
    print(f"RUN_DIR {rd.relative_to(ROOT)}  추가 호출 문항 {nre}  최종 정답 {sum(r['correct'] for r in results)}/{len(results)}  "
          f"최종 실패 {sum(r['final_failed'] for r in results)}  wall {wall}s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
