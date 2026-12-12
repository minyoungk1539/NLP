# 두 풀이 비교 판정(debate) 실험 (12/04, 아영)

최종 파이프라인 `ys_sc_perm_fx` 위에 한 부분만 바꾼 변형 `ys_sc_perm_fx_debate`를 fresh 420문항에서 돌려 비교했다.
정확도가 그대로라서 최종에는 넣지 않았다. 발표 p.12(Additional Explorations)에 쓰는 결과다.

## 무엇을 바꿨나

코드: `rag/pipelines/ys_debate.py` (`ys.py`는 건드리지 않음)

- 바꾸는 경우: 풀이 1·2의 답이 갈렸고, 둘 다 추론이 잘려서 강제 답변을 썼고, 남은 호출이 1번뿐일 때
- 원래(`ys_sc_perm_fx`): 세 번째 풀이를 새로 함 → 대부분 또 잘려서 버려지고 결국 풀이 1의 답으로 감
- 바꾼 것: 새로 푸는 대신 두 풀이의 잘린 추론과 각자의 결론(보기 내용)을 한 번에 보여 주고, "두 분석이 갈리는 지점을 찾아 어느 쪽이 맞는지 판정하라"를 reasoning none으로 1번 물음. 그 답이 세 번째 표가 된다.
- 그 밖의 경우(학칙, 두 표가 일치한 문항, 호출이 남아 있는 세 번째 표)는 `ys_sc_perm_fx`와 같다. 호출 수도 늘지 않는다.
- 아이디어 출처: Du et al. (2023), *Improving Factuality and Reasoning in Language Models through Multiagent Debate*, ICML 2024, arXiv:2305.14325. 논문은 여러 에이전트가 여러 라운드 토론하는 방식이고, 여기서는 이미 있는 두 풀이를 한 번 판정하는 방식이라 그대로 구현한 것은 아니다.

## 문항: fresh 420 (`data/dev/fresh_mmlu.csv`)

- `scripts/make_fresh.py`로 만듦 (12/03, 시드 1203, 과목당 최대 100)
- MMLU-Pro test split에서, 팀 브랜치 전체와 로컬 `data/`의 CSV에 한 번이라도 나온 문항(본문 앞부분 또는 MMLU-Pro qid 기준)을 모두 빼고 뽑았다. 개발에 쓴 적 없는 평가 전용 세트다.
- Law·Psychology·Business·Philosophy 각 100, History 20 (남은 역사 문항이 20개뿐이었음)
- 발표 500문항(`dev_mmlu_big2.csv`)과 겹치는 문항 없음. 연습 문항(`test_samples.csv`) 15번 하나가 걸러지지 않고 들어가 있다(F-HIS-05004).

## 결과 (각 1회 실행)

| 실행 | 파이프라인 | 정확도 | 평균 호출 |
|---|---|---|---|
| `fresh_team_1` | `ys_sc_perm_fx` (최종) | 75.71% (318/420) | 3.11 |
| `fresh_debate_1` | `ys_sc_perm_fx_debate` | 75.71% (318/420) | 3.11 |

debate 실행은 `fresh_team_1`의 호출 기록을 재사용하고 바뀐 호출만 새로 보냈다(실행 시간 47초). 그래서 풀이 1·2는 420문항 모두 두 실행이 같고, 차이는 판정 단계에서만 생긴다. 정확한 실행 명령은 각 폴더 `config.json`의 `argv`에 있다.

### 문항별 비교

판정 단계가 작동한 문항(풀이 1·2가 갈리고 둘 다 강제 답변, 호출 5회): **81개**

| | 기존 (세 번째로 다시 풀기) | debate (두 추론 비교 판정) |
|---|---|---|
| 81문항 정답 | 28 | 28 |
| 세 번째 표가 유효하게 나온 문항 | 15 | 77 |

- 81문항 중 4개를 새로 맞히고 4개를 새로 틀려서 상쇄됐다. 나머지 339문항은 답이 같다.
- 판정은 거의 항상 답을 냈지만(77/81), 44/81(54%)에서 두 풀이 어느 쪽도 아닌 제3의 보기를 골랐다. 프롬프트에 "둘 다 확실히 틀렸을 때만 다른 보기를 고르라"고 했는데도 그랬다. 이때는 표가 1:1:1로 갈려 결국 풀이 1의 답으로 가므로 기존과 결과가 같아진다.
- 한쪽 풀이를 고른 33문항에서 맞힌 것은 13개(39%)였다.
- 정답이 풀이 1이나 2 안에 이미 있던 문항은 52/81(64%)였다. 판정이 맞는 쪽을 골라냈다면 더 올라갈 여지가 있었지만, 같은 모델로는 골라내지 못했다.

## 파일

- `fresh_team_1/`, `fresh_debate_1/`: 실행 기록. `results.jsonl`(문항별 정답 여부·표), `calls.jsonl`(모든 LLM 호출의 입력·출력·추론), `config.json`, `summary.json`, `answers.csv`(제출 형식 답. 저장소 `.gitignore`가 `responses*.csv`를 막아서 이름을 바꿈)
- `leaderboard_NLP_taehee.csv`: 이 폴더에서 돌린 실행 전체 목록. 같은 브랜치의 `ys_prec.py`, `ys_tb.py` 실험 결과도 여기 있다.

## 재현

```bash
git fetch origin
git checkout ahyoung/debate
python run.py --pipeline ys_sc_perm_fx --input data/dev/fresh_mmlu.csv --output out_team.csv
python run.py --pipeline ys_sc_perm_fx_debate --input data/dev/fresh_mmlu.csv --output out_debate.csv
```

같은 설정이어도 실행마다 답이 조금씩 바뀌므로(temperature 0이어도 출력이 완전히 같지 않음), 따로 두 번 돌리면 풀이 1·2부터 달라져 위의 문항별 비교와 숫자가 다를 수 있다.
