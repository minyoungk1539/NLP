# 최종 파이프라인 재현 가이드 (`taehee/final`)

2026-12-02 · 태희 · 윤서 파이프라인(`ys_repro`)을 바탕으로 한 최종안 `ys_noctx_sc_fx`
결과 페이지(표·도식): https://claude.ai/artifact/7nA1F4zwFBi73arCMDFxzg (공유받은 사람만 열람 가능) · 같은 내용의 HTML: `ys/final/report_final.html`

## 1. 실행

```bash
pip install -r requirements.txt
cp .env.example .env            # UPSTAGE_API_KEY=... 입력 (ZIP·깃에 넣지 않기)

# 공식 명령 그대로 (run.py 기본 파이프라인 = ys_noctx_sc_fx)
python run.py --input data/test_samples.csv --output responses.csv
python eval.py responses.csv data/test_samples.csv
```

- 필요한 파일: `index/ewha_fixed800/` (학칙 인덱스, 저장소에 포함). **외부 Corpus(`index/ext_v1/`, 133MB)는 최종안에 필요 없다.**
  윤서 원본(`ys_repro`) 등 MMLU 검색을 쓰는 변형만 이것을 읽는다 (받는 법은 `EXPERIMENT_ys.md` 실행 방법 1).
- 실행 시간: 25문항 약 5~7분 (`--workers 4` 기본). 여러 실행을 동시에 돌리면 키 한도(채팅 100 RPM)를 `UPSTAGE_CHAT_RPM`으로 나눈다.
- 호출 로그: `runs/<실행>/calls.jsonl` (문항·호출마다 파라미터, 본문, 숨은 추론, finish_reason). 문항당 5회 한도는 `rag/llm.py`의 `QuestionSession`이 강제한다.

## 2. 최종 파이프라인 (`rag/pipelines/ys.py`, `ys_noctx_sc_fx`)

| 분기 | 처리 | 호출 |
|---|---|---|
| 라우팅 | 문제에 한글 또는 "Ewha"가 있으면 학칙, 아니면 MMLU (규칙) | 0 |
| 학칙 | 문항 전체로 Dense + BM25 검색(RRF) Top5 → 풀이(reasoning low, t=0) | 1~2 |
| MMLU | 검색 없이 문항만으로 풀이 2회(low, t=0) → 같으면 그 답, 다르면 3회째 풀이 → 다수결(동률이면 1회째) | 2~5 (평균 2.9) |
| 공통 | 풀이에 `[ANSWER]` 태그가 없으면(잘림 `length` 또는 빈 본문 `stop`) 앞선 추론을 보여 주고 강제 답변 1회(reasoning none) | 남는 호출 |

모든 호출: `solar-mini4-260922`, `max_tokens=4096`, temperature 0.

### 윤서 원본에서 바꾼 것

| 구성 요소 | 윤서 원본 `ys_repro` | 최종 `ys_noctx_sc_fx` |
|---|---|---|
| MMLU 검색 분석 호출 (질의 생성) | 있음 | **삭제** |
| MMLU 외부 Corpus Top5 컨텍스트 | 있음 | **삭제** |
| 시스템 프롬프트 | 검색 문단 사용 안내 포함 | 그 두 문장만 삭제 |
| MMLU 풀이 | 1회 | **2회, 갈리면 3회 다수결** |
| 강제 답변 조건 | 잘림(length)만 | **잘림 + 빈 본문(stop)** (`force_stop`) |
| 학칙 분기 | Dense+BM25 RRF Top5 → low | 그대로 (+ 빈 본문 복구) |

선택안 `ys_sc_perm_fx`: 2·3회째 풀이에서 선택지 순서를 바꿔(뒤집기·절반 회전) 보여 주고 답 글자를 원래대로 되돌린다. 호출 수 같음.
전체 +1.2%p(0.0 ~ +2.5)로 약한 경향뿐이라 기본값으로는 두지 않았다. 쓰려면 `--pipeline ys_sc_perm_fx`.

## 3. 결과 요약 (정확도 %, 실행 1~2회 평균)

| 데이터셋 | LLM only | Baseline RAG | 윤서 원본 | **최종** | 선택안 |
|---|---|---|---|---|---|
| 공식 25 (`test_samples.csv`) | 64.0 | 72.0 | 90.0 | 82.0 | 88.0 |
| dev 135 (`dev_all.csv`: 학칙 47 + MMLU 88) | 54.8 | 67.4 | 76.7 | **78.1** | 80.0 |
| MMLU-Pro big 500 / holdout 150 | 65.6 / 66.7 | 63.0 / 63.7 | 73.6 / 71.3 | **77.1 / 74.0** | (고른 세트) |
| MMLU-Pro big2 500 (새 표본) | 62.6 | 59.4 | 68.6 | **74.6** | 74.2 |
| MMLU-Pro 잠근 300 (`mmlu_test.csv`) | 62.3 | 56.0 | 64.7 | **71.0** | 72.5 |

- 공식 25에서는 윤서 원본이 높다. 차이는 MMLU 3문항(S-016·S-018·S-021)인데, 그중 두 문항은 외부 Corpus 상위 청크에 정답 근거가 그대로 있었다.
  처음 보는 MMLU-Pro 문항(1,450개)에서는 검색 제거가 꾸준히 낫다(새 표본 +4.8%p, 잠근 세트 +4.7%p, 95% 구간 모두 0 초과).
- 과목별 표·도식·검증 과정은 결과 페이지 참고.

## 4. 파일

| 경로 | 내용 |
|---|---|
| `rag/pipelines/ys.py` | 윤서 파이프라인 포트 + 모든 변형 (`ys_repro`, `ys_noctx_fx`, `ys_noctx_sc_fx`, `ys_sc_perm_fx`, 실험 변형) |
| `data/dev/` | `dev_all.csv`(135), `dev_mmlu_big.csv`(500), `dev_mmlu_holdout.csv`(150), `dev_mmlu_big2.csv`(500, 새 표본), `mmlu_test.csv`(300, 잠근 세트), `dev_ewha47.csv` |
| `ys/r2/replay_run.py` | 기존 실행의 호출 기록을 재사용하고 바뀐 호출만 API로 보내는 실행기 (앞부분이 같은 변형 비교용) |
| `ys/final/agg.py`, `build.py` | 결과 표 집계 → `report_final.html` 생성 (`runs/`가 있어야 함) |
| `ys/r2/compare.py`, `cmp650.py`, `robust.py`, `perm_final.py` | paired bootstrap 비교 스크립트 |
| `ys/big/`, `ys/r2/` | 오류·근거 분석 스크립트와 이전 보고서 HTML |

재현 예시 (표의 한 칸):

```bash
python run.py --pipeline ys_noctx_sc_fx --input data/dev/mmlu_test.csv --output out_lock.csv --workers 16 --run-name lock_r1
python run.py --pipeline ys_repro       --input data/dev/mmlu_test.csv --output out_lock_repro.csv --workers 16 --run-name lock_r1   # index/ext_v1 필요
```

같은 설정도 MMLU 답이 실행마다 15~20% 바뀌므로(500문항 정확도 최대 2.8%p 차이), 비교는 여러 실행·세트를 합쳐서 본다.
