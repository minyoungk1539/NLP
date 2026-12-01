# 윤서(oesnooy) 파이프라인 재현 + 추가 개선 실험

2026-12-01 · 태희 · 브랜치 `taehee/ys-plus` (`taehee/v9` 기반)

윤서 브랜치 [`oesnooy/experiments/dev-v1-114`](https://github.com/minyoungk1539/NLP/tree/oesnooy/experiments/dev-v1-114)의 파이프라인을
우리 공용 실행기(`run.py` + `rag/`)에 옮겨 **MMLU-Pro holdout 150문항**(`data/dev/dev_mmlu_holdout.csv`, 분야별 30문항)에서 다시 돌리고,
그 위에 개선 변형 4개를 비교했다. 결과 요약은 아래 [결과](#결과). 그림이 있는 분석 페이지: https://claude.ai/artifact/TAV8K2TjfR4b2jf2u3apn9 (공유받은 사람만 열람 가능).

## 옮긴 파이프라인 (`rag/pipelines/ys.py`, 프롬프트 문구는 원본 그대로)

| 분기 | 호출 1 | 호출 2 | 호출 3 |
|---|---|---|---|
| 외부(MMLU) | 검색 분석 (`reasoning_effort=none`) → 검색 질의 1개 | Top5 기반 풀이 (`low`) | 풀이가 `finish_reason=length`로 잘리고 답이 없을 때만 강제 답변 (`none`) |
| 학칙 | Q1(문제+선택지) Dense+BM25 RRF Top5 풀이 (`low`) | 잘렸을 때만 강제 답변 (`none`) | – |

- 외부 Corpus: 윤서 Chroma v1 릴리스의 `external_corpus` (위키백과 + 공개 교재 299문서, 27,930청크, 800자/150 겹침, `solar-embedding-2`).
  전수 cosine Top5. 라우팅: 문제에 한글 또는 `Ewha`가 있으면 학칙.
- 모든 호출 `temperature=0`, `max_tokens=4096`, 모델 `solar-mini4-260922`, 문항당 ≤5회 (`QuestionSession`이 강제).

## 개선 변형

| 파이프라인 | 바꾼 점 | 최대 호출 |
|---|---|---|
| `ys_repro` | 윤서 원본 재현 | 3 |
| `ys_mq` | 검색 질의를 생성 질의 + Q1 두 개로 Dense 검색 후 RRF (LLM 호출 추가 없음) | 3 |
| `ys_med` | 외부 풀이 `reasoning_effort=medium` | 3 |
| `ys_vote3` | 외부 풀이 3표 다수결 (2·3표는 temperature 0.7), 잘린 표는 남는 호출로 강제 답변 | 5 |
| `ys_adapt` | 잘리지 않은 문항은 그대로(2호출). **잘린 문항에만** 강제 답변 + reasoning none 풀이 2표(t=0, 0.7) 다수결 | 5 |

## 결과

**MMLU-Pro holdout 150문항** (분야별 30, `data/dev/dev_mmlu_holdout.csv`). 비교군 llm_only·v9는 11/24 같은 세트 2회 실행값.

| 파이프라인 | 실행별 정확도 | 평균 | 법 | 심리 | 경영 | 철학 | 역사 | 평균 호출 |
|---|---|---|---|---|---|---|---|---|
| llm_only | 65.3 / 68.0 | 66.7 | 45.0 | 83.3 | 73.3 | 71.7 | 60.0 | 1.00 |
| v9_med_vote3 | 70.0 / 71.3 | 70.7 | 55.0 | 81.7 | 80.0 | 70.0 | 66.7 | 3.27 |
| **ys_repro** | 70.0 / 72.7 | **71.3** | 56.7 | 81.7 | 76.7 | 80.0 | 61.7 | 2.38 |
| ys_mq | 71.3 | 71.3 | 53.3 | 80.0 | 80.0 | 73.3 | 70.0 | 2.37 |
| ys_med | 71.3 / 72.0 | 71.7 | 60.0 | 78.3 | 78.3 | 73.3 | 68.3 | 2.34 |
| ys_adapt | 68.7 | 68.7 | 50.0 | 76.7 | 76.7 | 76.7 | 63.3 | 2.98 |
| ys_vote3 | 72.0 | 72.0 | 60.0 | 76.7 | 83.3 | 73.3 | 66.7 | 4.44 |

- 학칙(`data/dev/dev_ewha.csv` 35문항, ys_repro): **97.1%** (34/35), 평균 1.03호출.
- 윤서 보고값(MMLU 150문항 77.2%)은 재현 2회(70.0 / 72.7)보다 약 6%p 높다. 평가 세트·Corpus 버전·1회 실행 여부 확인 필요.
- ys_repro vs llm_only: 문항별로 22개 더 맞히고 13개 더 틀림. vs v9: 15 / 12.
- 같은 설정 재실행 시 150문항 중 26개(17%) 답이 바뀐다 → 1%p 안팎 차이는 잡음.

### 잘림 분석 (ys_repro 2회)

- 외부 풀이(`low`, 4096토큰)가 숨은 추론만으로 한도를 다 써서 잘린 문항: 60 / 52개 (2회 모두 44개, 그중 법 19개).
- 강제 답변 정답률 46.4% (112건) vs 잘리지 않은 풀이 86.2% (188건).
- 2회 모두 잘린 44문항의 정답률: llm_only 35.2, v9 39.8, ys_repro 40.9, ys_med 42.0, ys_adapt 34.1.
  한 번도 안 잘린 82문항: 86.0 / 89.6 / 89.0 / 87.2 / 90.2. **방법 간 차이는 사실상 이 44문항에서만 난다.**
- ys_adapt에서 잘린 문항의 reasoning none 풀이(40.8%)가 강제 답변(44.9%)보다 약해 다수결이 오히려 깎였다(38.8%).

### 결론

1. 팀 기본은 윤서 방식(ys_repro) 제안: v9와 같은 수준의 정확도, 더 적은 호출, 외부 Corpus 근거.
2. 추가 개선 4종은 잡음 범위이거나 더 낮다. ys_vote3는 72.0%로 원본과 같은 수준(13개 더 맞힘 / 12개 더 틀림)인데 호출은 4.4회로 거의 두 배, ys_adapt는 68.7%.
3. 다음 개선은 잘리는 문항(주로 법·역사)의 추론 길이를 줄이거나 근거를 더 정확히 주는 쪽.

## 실행 방법

```bash
# 1) 윤서 Chroma v1 받기 (172MB): https://github.com/minyoungk1539/NLP/releases/tag/chromed_v1_v2-a%2Fb → chroma-v1.zip
#    압축을 풀어 나온 chroma_db/ 경로를 아래에 넣는다
pip install chromadb            # 내보내기에만 필요 (실행 중에는 numpy만 씀)
python scripts/export_ext_corpus.py <압축 푼 폴더>/chroma_db index/ext_v1   # vectors.npy + chunks.jsonl (임베딩 호출 없음)

# 2) 실행 (.env에 UPSTAGE_API_KEY)
python run.py --pipeline ys_repro --input data/dev/dev_mmlu_holdout.csv --output out_ys.csv --workers 8
python run.py --pipeline ys_adapt --input data/test_samples.csv --output responses.csv

# 3) 분야별 집계 (runs/<실행>/results.jsonl 사용)
python scripts/analyze_runs.py data/dev/dev_mmlu_holdout.csv ys_repro=runs/<r1>,runs/<r2> ys_adapt=runs/<r1>
```

- 여러 실행을 동시에 돌릴 때는 키 하나의 한도(채팅 100 RPM)를 나눠 쓰도록 `UPSTAGE_CHAT_RPM=22`처럼 프로세스마다 낮춘다.
- `rag/llm.py`는 응답의 숨은 추론(`reasoning`)과 `finish_reason`을 기록하도록 바꿨다 (강제 답변에 필요).
- 문항별 결과는 `results/ys/*.csv` (question_id, subject, gold, pred, correct, calls, forced, query).
