# Dev v1 114/135 실행 기록

**2026-11-27 KST · 114/135 (84.44%) = 외부 68/88 + 학칙 46/47.** 두 분기는 같은 B-low 풀이·복구 구조를 사용했다. 합산에 사용한 원본 실행과 당시 결과 디렉터리는 다음과 같다.

| 분기 | 실험 및 조건 | 원본 실행 경로 | 결과 경로 |
|---|---|---|---|
| 외부 88문항 | 2-C-1 Raw Pre-Retrieval Reasoning · `none:dense` | `runs/exp2c1_20261127/` (답변 실행 `answer_20261127-162720/`) | `results/exp2c1_raw_preretrieval_dev_v1/` |
| 학칙 47문항 | 2-B-3-B Query Ablation & Keyword Coverage-Aware Retrieval · Q1 Hybrid B-low | `runs/exp2b3b_20261127/20261127-131914_ewha_hyb_q1/` | `results/exp2b3b_query_coverage_dev_v1/` |

외부 채점 기록은 `condition_results.jsonl`의 `effort=none, method=dense` 88행과 `accuracy.csv`에서 확인했다. 학칙은 `results.jsonl` 47행과 `ewha_evaluation.csv`에서 확인했다. 아래 설명의 호출 번호는 문항의 실제 순서다. 로그의 `r1_low`와 `r2_force`는 **풀이 단계 내부**의 번호다.

## 라우팅과 검색

1. Dev v1 `data/dev/dev_all.csv`에서 각 문제와 전체 선택지를 `Question.render()`로 만든다(Q1). 2-B-3-B는 저장 Q1 벡터로 학칙 컬렉션을 전수 cosine 검색한다. 보존된 라우터는 Q1에 한글 음절이 있거나 단어 `Ewha`가 대소문자 무관하게 있거나 학칙 Top-1 cosine이 0.50 이상이면 학칙으로 라우팅한다. 외부 2-C-1은 2-B-3-B의 저장된 분류를 읽는다. 라우터는 LLM과 CSV의 domain 열을 사용하지 않는다.
2. **학칙**은 `chroma_db`의 `ewha_fixed800`(75청크)을 사용한다. Q1 저장 벡터(`solar-embedding-2-query`)의 exact cosine Top50과 Q1 BM25 B1 Top50을 동일 가중치 RRF(`k=60`)로 합친다. B1은 질의 토큰 반복을 반영하며 `k1=1.2, b=0.75`다. BM25는 양수 점수 항목만 후보로 넣는다. 청크를 ID 기준으로 합쳐 순위를 정한 뒤 상위 5개를 풀이에 보낸다. 학칙용 별도 LLM 검색 계획기는 없다.
3. **외부**는 첫 LLM 호출에서 필요한 정보, 검색 질의, 학문 분야, 추천 검색 방식을 생성한다. Python이 Markdown 강조표기를 제거하고 네 필드의 헤더를 정규식으로 찾으며, 검색 질의 값의 첫 줄을 채택한다. 분석 종료 사유가 `length`이거나 질의가 비면 Q1과 저장 Q1 벡터를 쓰도록 되어 있다. 해당 88문항의 fallback은 0건이다. 생성 질의는 중복 제거 후 `solar-embedding-2-query`로 임베딩한다. 보존된 집계의 176개 고유 질의·6요청은 `none`과 `low` 분석 조건의 합계다.
4. 외부 `chroma_db/external_corpus` Corpus v1(`ext-d61ec9ca52`, 27,930청크)의 exact cosine Top50 중 상위 5개를 풀이에 보낸다. 유사도는 저장 인덱스에서 전수 비교한다. BM25 B3도 비교용으로 계산했으나 68/88 조건은 추천 검색 방식과 무관하게 Dense로 고정됐다. 필요한 정보·학문 분야·추천 방식 등 분석 출력은 풀이 입력에 전달되지 않는다. 학칙·외부 컬렉션의 보존 설정은 800자 고정 청킹, 150자 겹침이다. 외부 passage 임베딩 설정은 `solar-embedding-2-passage`다.

## 공통 B-low 풀이·복구

| 분기 | 1회차 | 2회차 | 3회차 |
|---|---|---|---|
| 외부 | 검색 분석 `none` | Top5 기반 풀이 `low` | 풀이가 토큰 한도에 도달하고 답 추출에 실패했을 때만 강제 답변 `none` |
| 학칙 | Top5 기반 풀이 `low` | 같은 조건에서만 강제 답변 `none` | 해당 없음 |

- 최초 풀이에는 경로별 system 메시지와 단일 user 메시지를 보낸다. user 메시지는 `Context:` 아래 순위와 본문을 붙이고, `Question:` 아래 원본 문제와 전체 선택지를 둔 다음 `Valid letters:`로 허용 선택지를 적는다. 학칙은 청크마다 `[순위] (학칙 p.쪽)` 또는 페이지 범위, 외부는 `[순위] 문서 제목`을 붙인다.
- Python은 응답 본문에서 문항에 허용된 선택지 글자를 찾는다. 보존된 파서는 정식 `[ANSWER]: (X)`의 마지막 유효 매치부터 확인한다. 이후 느슨한 answer 태그, 한국어 ‘정답’, ‘answer is’, 마지막 줄의 단일 글자 및 선택지 시작 패턴 순서로 검사한다. 답을 찾으면 `length`라도 즉시 확정한다. 채점은 추출한 글자와 gold의 일치 여부다.
- 답 추출 실패 시 `finish_reason=length`인 경우에만 복구한다. 같은 system 메시지와 원래 user 메시지 뒤에 이전 내부 추론 전문, 비어 있지 않으면 이전 출력 본문, 강제 답변 지시와 허용 글자 목록을 덧붙인다. API 오류나 `stop` 등 기타 종료의 추출 실패는 풀이 단계에서 종료한다. 복구도 같은 방식으로 추출하며, 실패하면 답 없이 종료한다. 추가 검색, 별도 청크 평가, Strict JSON은 사용되지 않았다.
- 외부 다중 조건 배치 실행기에는 API 오류로 답을 얻지 못한 작업을 60초 대기 후 재실행하는 상위 로직이 있었다. 보존된 재실행 1건은 실제 입력 메시지를 대조한 결과 `none:bm25_b3`에 속하며, `none:dense`에는 해당하지 않는다.
- 외부는 검색 분석 88회, 최초 풀이 88회, 강제 답변 29회로 LLM 205회가 기록됐다. 학칙은 신규 최초 풀이 44회, 신규 강제 답변 2회였다. S-009, S-012, E-013은 `runs/20261126-235150_ef_expB_low_lenonly/`의 v1 B-low 결과를 재사용했다. 재사용은 같은 문항에서 system과 user 메시지 전체가 일치하는 경우에 적용된다. 재사용 원본은 2026-11-26 23:51:50 KST에 시작했다.

## API 설정과 원본 확인 범위

실제 호출 로그의 `params`에서 세 호출 유형 모두 `temperature=0.0`, `max_tokens=4096` 및 위 표의 `reasoning_effort`를 확인했다. 보존된 설정과 백엔드 코드는 `solar-mini4-260922`, Upstage OpenAI 호환 엔드포인트, 120초 타임아웃, SDK 자동 재시도 0을 지정한다. 원본에는 SDK에 넘긴 메시지·호출별 생성 설정과 응답·사용량 로그가 있으며, 전송된 HTTP 헤더나 원시 요청 바이트는 확인할 수 없다.

## 코드 출처와 실행 전제

[참고 코드](reference_code/)는 후속 실험에 보존된 관련 소스다. 당시 실행 파일의 커밋·해시는 확인되지 않았다. 참고 코드의 실행기에는 비교 조건도 포함되어 있다. 동작을 재현하려면 별도로 관리되는 Dev v1, 컬렉션, 질의 벡터, 실행 설정과 API 자격 증명이 필요하다.

| 코드 | 역할 |
|---|---|
| [raw_preretrieval.py](reference_code/scripts/raw_preretrieval.py) | 외부 분석 프롬프트·질의 파싱·검색·풀이 실행 |
| [query_ablation_eval.py](reference_code/scripts/query_ablation_eval.py) | 학칙 Q1 Hybrid 검색과 풀이 실행 |
| [ext_llm_eval.py](reference_code/scripts/ext_llm_eval.py) | 외부 B-low 풀이·분기 |
| [nr_recovery.py](reference_code/scripts/nr_recovery.py) | 강제 답변 프롬프트 |
| [prompts.py](reference_code/rag/prompts.py) | 분기별 system 메시지와 풀이 입력 형식 |
| [answer.py](reference_code/rag/answer.py) | 답안 추출 |

## 프롬프트 템플릿

### 외부 검색 분석


````text
Analyze the question and determine what information should be retrieved to answer it.

Return the following:
- Information needed
- Search query
- Relevant academic field
- Recommended retrieval method (Dense or BM25)

Question:
{question_with_choices}

Use exactly this output format (one search query only):
Information needed: <text>
Search query: <text>
Relevant academic field: <text>
Recommended retrieval method: <Dense or BM25>
````


### 최초 풀이 system 프롬프트

**SYSTEM_RAG**

```text
You are a careful expert who answers multiple-choice questions. Questions may be written in Korean or English. You are given passages retrieved from the Ewha Womans University regulations (이화여자대학교 학칙). Use them when they are relevant to the question; if they are not relevant, rely on your own knowledge. Reason briefly, then give your final choice.
Finish your reply with exactly one final line of the form [ANSWER]: (X), where X is one of the valid option letters. Do not write the [ANSWER] tag anywhere else.
```

**SYSTEM_RAG_EXT**

```text
You are a careful expert who answers multiple-choice questions. Questions may be written in Korean or English. You are given passages retrieved from reference texts (Wikipedia articles and open university textbooks). Use them when they are relevant to the question; if they are not relevant, rely on your own knowledge. Reason briefly, then give your final choice.
Finish your reply with exactly one final line of the form [ANSWER]: (X), where X is one of the valid option letters. Do not write the [ANSWER] tag anywhere else.
```

### 강제 답변 프롬프트

**FORCE**

```text
---
PREVIOUS ATTEMPTS (unverified intermediate result)
Previous attempts at this question stopped before giving a valid final answer. The latest reasoning is below. Treat it as an unverified draft that may contain errors.
<previous_reasoning>
{prev}
</previous_reasoning>
{prev_resp}
Instructions: This is the final attempt. Based on the previous reasoning, you MUST now choose exactly one of the valid options. Do not restart the derivation. State your choice in one or two sentences and end with the required [ANSWER]: (X) line, where X is one of the valid letters.

{letters}
```
