# v9: 현재 최고 설정 (추론 medium + MMLU 다수결 3표)

이 브랜치(`exp/v9-best`)는 `main` 위에 v9 실행에 필요한 코드, 인덱스, 평가 문항만 더한 것이다.
`main`과 달리 `run.py`의 `DEFAULT_PIPELINE`이 `v9_med_vote3`로 되어 있다.

## v9가 하는 일
| 단계 | 내용 |
|---|---|
| 라우팅 | 질문에 한글이나 `Ewha`가 있으면 학칙 문항, 아니면 MMLU 문항 |
| 학칙 문항 | 조 단위 인덱스 `index/ewha_article`(263청크)에서 dense와 BM25를 RRF로 합쳐 상위 8개 검색. 근거 조문을 인용하게 하는 프롬프트, `reasoning_effort=medium`, 1회 호출 |
| MMLU 문항 | 검색 없음. 단계적 추론 프롬프트, `reasoning_effort=medium`, 3회 호출 다수결(1회차 temperature 0, 2·3회차 0.7) |
| 공통 | `max_tokens=4096`. 세 표 모두 추론이 잘려 답이 없으면 답 글자만 받는 복구 호출 1회 |
| 호출 수 | 문항당 평균 2.5~3.3회, 최대 4회 (규칙 5회 이내) |

코드 위치
- 설정: `rag/pipelines/improved.py`의 `v9_med_vote3`
- 조 단위 청킹: `rag/corpus_article.py`
- BM25: `rag/bm25.py`
- API 속도 제한과 재시도: `rag/llm.py`, `rag/retry.py`

## 재현 방법
```bash
pip install -r requirements.txt
cp .env.example .env          # 각자 UPSTAGE_API_KEY 입력 (.env는 커밋 금지)

# 개발셋 135문항 (공식 25 + 학칙 자작 35 + MMLU-Pro 75), 약 16분
python run.py --input data/dev/dev_all.csv --output out_v9_dev.csv --workers 6 --run-name r1

# 확인용 MMLU-Pro 150문항, 약 26분
python run.py --input data/dev/dev_mmlu_holdout.csv --output out_v9_holdout.csv --workers 5 --run-name r1

# 비교 기준 (각 2분 이내)
python run.py --pipeline llm_only --input data/dev/dev_mmlu_holdout.csv --output out_llm.csv --run-name r1
```
- 결과는 `runs/<시각>_<파이프라인>_<이름>/`에 저장되고, 점수는 `runs/leaderboard.csv`에 한 줄씩 쌓인다.
- 여러 실험을 순서대로 돌리려면 `scripts/run_queue.py`를 쓴다. 끊긴 뒤 다시 실행하면 이미 끝난 실행은 건너뛴다.
  ```bash
  python scripts/run_queue.py --input data/dev/dev_mmlu_holdout.csv llm_only:r1 v9_med_vote3:r1 v9_med_vote3:r2
  ```
- `data/dev/dev_mmlu_holdout.csv`는 `python scripts/make_holdout.py --per-subject 30 --seed 7`로 다시 만들 수 있다. 다시 만든 파일이 커밋된 파일과 바이트 단위로 같은 것을 확인했다. 개발셋, 연습 문항과 겹치지 않으며, 5과목에서 30문항씩 뽑았다.

## 기대 결과
2회 실행 기록은 `results/leaderboard_v9.csv`에 있다.

| 설정 | 개발셋 전체 | 학칙 47 | MMLU 88 | 확인용 MMLU 150 |
|---|---|---|---|---|
| LLM only | 54.8 | 47.9 | 58.5 | 66.7 |
| Baseline RAG | 66.3 | 95.7 | 50.6 | 63.7 |
| v5 (v9에서 추론·다수결 뺌) | 73.7 | 96.8 | 61.4 | 67.7 |
| v6 medium (다수결 뺌) | 76.3 (1회) | 95.7 | 65.9 | 68.3 |
| **v9** | **80.7** | **97.9** | **71.6** | **70.7** |

- **실행마다 점수가 흔들린다.** temperature 0인 호출도 실행마다 답의 약 20%가 바뀐다. 1회 결과는 개발셋 기준 ±1.5%p 안팎으로 달라질 수 있으니, 비교할 때는 2회 이상 평균을 본다.
- **MMLU 이득은 확인용 150문항 수치로 본다.** 개발셋은 설정을 고르는 데 쓴 문항이라 v9의 MMLU 이득(+13%p)이 부풀려져 있다. 처음 보는 150문항에서는 LLM only보다 +4.0%p이고, 나아진 문항 16개, 나빠진 문항 7개다(부호검정 p≈0.09).
- **학칙 쪽은 개발셋이 거의 천장이다(96~100%).** 검색 개선 효과를 재려면 더 어려운 학칙 문항이 필요하다.

## 시도했지만 v9보다 낫지 않았던 것
개발셋 2회 평균이다. 개발셋에서 MMLU 실행 간 표준편차는 1.8%p다.

| 시도 | 결과 |
|---|---|
| 잘린 숨은 추론을 넘겨주고 결론만 받는 복구 | 80.0, 호출 수만 증가 |
| 추론을 짧게 하라는 지시 | 80.4 |
| MMLU에 위키백과 발췌 추가 (api.php) | 79.3, 철학 하락 |
| 다수결 4표 | 79.6 |
| 1981 부칙 성적점 표 복원 | 79.3, 점수 변화 없음 |

이 코드들은 이 브랜치에 넣지 않았다.

## 알려진 문제 (제출 전에 고칠 것)
- **문항당 5회 규칙 위험:** 응답이 120초를 넘으면 OpenAI SDK와 `rag/retry.py`가 같은 요청을 다시 보낸다. 서버는 앞 요청을 이미 실행했을 수 있는데, `QuestionSession`은 1회로만 센다. 실험 중 호출 6,247회 가운데 15회가 120초를 넘었다.
- **추론 잘림:** MMLU 답 호출의 약 37%가 숨은 추론에서 4096토큰에 걸려 본문이 비어 있다. 이런 문항은 정답률이 낮고, 가장 큰 손실 지점이다.
- **실행 시간:** 문항이 많은 평가셋에서는 시간이 길어진다(150문항에 약 26분). 조교에게 채점 시간 제한을 확인해야 한다.
- **MMLU-Pro 사용 범위:** MMLU-Pro 문항은 평가용으로만 쓴다. 검색 소스나 few-shot 예시로 넣으면 과제 규칙상 0점 위험이 있다.
