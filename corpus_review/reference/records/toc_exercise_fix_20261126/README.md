# 점선 없는 목차·연습 상자 제외 재구축과 로그 절대경로 정리 (2026-11-26, Baseline v0)

최종 검수의 FAIL 3건을 고친 기록이다.
1. 외부 자료 목차 제외 FAIL: Lyryx Financial Accounting, Rebus Intro to Philosophy: Ethics, UNG Managerial Accounting에 점선 없는 목차가 남아 있었다.
   - 다시 검수하다가 CALI Torts·Criminal Law에 자가점검 퀴즈·에세이 과제·소크라테스식 질문·가상 사례 문제와 장 목차("Sections in Chapter N")가 남은 것도 찾았다. 연습문제 제외 조건에 해당하므로 함께 고쳤다.
2. 문서 불일치 FAIL: 문서에는 목차를 뺐다고 적혀 있었다. 1을 고친 뒤 문서를 실제 상태에 맞췄다.
3. 절대경로 FAIL: 로그 2개에 로컬 절대경로가 있었다. 둘 다 오류 traceback에서 나온 것이다.

## 1. 보존 (변경 전)

| 대상 | 보존 위치 |
|---|---|
| `chroma_db/` 전체 (v6-pure `ext-cf9654f6f8` + 학칙) | `backup/chroma_db_before_toc_exercise_fix_20261126-095727/` (이동) |
| 5개 자료의 이전 가공본 | `corpus/processed_archive/pdf-outline-v2/`(Lyryx·Rebus Ethics), `pdf-v6q/`(UNG), `pressbooks-html-v1/`(CALI 2권) |
| 5개 자료의 이전 구조 sidecar | `corpus/structure_archive/` |
| 이전 스냅샷 | `corpus/index_snapshots/ext-cf9654f6f8/` |
| 절대경로 정리 전 로그 원본 | `backup/log_originals_before_path_redaction_20261126/` (로컬 경로가 들어 있어 공유 금지) |

원본(`corpus/raw_sources/`)은 바꾸지 않았다. 권리 상태·활성 자료·HOLD도 바꾸지 않았다.

## 2. 가공 규칙 (`rag/corpus_processing.py`, `scripts/reprocess_source.py`)

| 자료 | 이전 → 새 규칙 | 뺀 것 |
|---|---|---|
| Lyryx Introduction to Financial Accounting | `pdf-outline-v2b` → `pdf-outline-v2c` | "Table of Contents" 목차 1블록, 2,616자 |
| Rebus Introduction to Philosophy: Ethics | `pdf-outline-v2b` → `pdf-outline-v2c` | "CONTENTS" 목차 1블록, 1,021자 |
| UNG Principles of Managerial Accounting | `pdf-v6q` → `pdf-v6qt` | 문서 맨 앞 목차 잔여 2줄, 61자 |
| CALI Tort Law (Said) | `pressbooks-html-v1` → `pressbooks-html-v2` | 연습 상자 26개, 20,676자 (퀴즈 12, 에세이 과제 5, 소크라테스식 질문 4, 가상 사례 5) |
| CALI Criminal Law (Ristroph) | `pressbooks-html-v1` → `pressbooks-html-v2` | 퀴즈 상자 14개, 'Question Set' 제목 14줄, 장 목차 4곳 |

- **목차 v2** (`drop_toc_blocks_v2`)는 기존 점선 목차 규칙에 두 가지를 더한다.
  - 문서 앞 15% 안의 'CONTENTS'/'Table of Contents' 제목부터, 목차 첫 항목 제목이 본문에 다시 나오기 직전까지를 뺀다. 바로 앞의 'Chapter N' 줄은 본문으로 남긴다.
  - 안전장치: 구간의 모든 줄이 100자 이하이고, 60자를 넘으며 마침표로 끝나는 문장 줄이 없고, 600줄 이하일 때만 뺀다.
  - 문서 맨 앞에 남은 'Chapter N: 제목' 줄도 뺀다. 2줄 이상 이어지고, 각 제목이 뒤 본문에 다시 나올 때만이다.
- **pressbooks-html-v2**는 HTML 단계에서 다음을 통째로 뺀 뒤 v1과 같게 처리한다.
  - `textbox--exercises` 상자
  - 제목이 'Check/Reflect On/Expand On Your Understanding'으로 시작하거나 'Hypothetical'이 든 상자
  - 'Question Set N-M' 제목
  - 'Sections in Chapter N'과 그 아래 페이지 안 링크 목록
  - 'Exam Tip' 상자와 일반 본문 인용 상자는 남긴다.
- 뺀 원문은 가공 기록 JSON의 `toc_blocks`와 `report.boxes`에 그대로 있다.
- 이전 규칙을 다시 돌린 결과가 지금 가공본과 같은지 5개 모두 먼저 확인했다. 같은 검사를 활성 파일 자료 25개 전체에 돌렸고, 걸린 것은 위 3개 자료뿐이었다.
- 구조 sidecar
  - `rag/doctree.py`가 pressbooks-html-v2 가공기로 구조를 비교하도록 고쳤다. 처음 재가공 때는 v1으로 비교해서 CALI 구조가 '없음'으로 저장됐고, 고친 뒤 다시 만들었다(changelog에 기록).
  - 결과: Torts 75개, Criminal Law 30개(지운 장 목차 제목 4개만큼 줄어듦). 299/299 최신이다.
- ATTRIBUTION의 '변경' 표시에 "퀴즈·과제·연습 사례 상자 N개 제외"와 "목차 N곳 제외"를 넣었고, `corpus/upload/`를 다시 준비했다(원본 파일은 그대로).

## 3. 재임베딩 (`scripts/rebuild_corpus.py` plan → embed → sync)

| 항목 | 값 |
|---|---|
| 새 임베딩 | 3,604청크 (바뀐 5개 자료), 113요청, **672,850토큰, $0.013457** (`embed.log`, `embed_usage.json`, `corpus/embedding_usage.csv`). 배치 벡터 원본은 `backup/prebuild_ext-d61ec9ca52/` |
| 재사용 | 24,326청크 (본문이 같은 기존 벡터) |
| 요청 한도 | 429로 한 번 멈췄고, 60초 뒤 저장된 배치부터 이어서 실행했다 (SDK 재시도 없음) |
| 새 DB | 빈 `chroma_db_staging/`에 공식 sync(미리 만든 벡터만 사용) + 학칙 `create_from_index` → 검증 후 `chroma_db/`와 교체 (`sync.log`) |
| Corpus | v6-pure2 **`ext-d61ec9ca52`**: 299문서, 27,930청크 (위키 274문서 16,302 / 파일 25문서 11,628) |
| 학칙 | `ewha_fixed800` 75청크 (바꾸지 않음, 같은 numpy 인덱스에서 옮김) |

## 4. 로그 절대경로

- `records/pure_chunking_rebuild_20261126/embed.log`(84곳)와 `corpus/selection/sync_textbooks.log`(7곳)의 경로를 상대 경로로 바꿨다. 경로 표기만 바뀌었다.
- 원인 차단:
  - `rag/safe_log.py`: `rag`를 import하면 처리되지 않은 예외의 traceback을 상대 경로로 출력한다.
  - `run.py`: `results.jsonl`의 오류 traceback도 같은 방식으로 바꾼다.
  - 이번 `embed.log`에는 절대경로가 0곳이다.
- `corpus.py audit`에 "로컬 절대경로 없음 (로그·기록)" 항목을 더했다. `records/`·`corpus/`의 로그·기록 파일과 README·HANDOFF·CLAUDE.md를 검사한다.

## 5. 검증

- `staging_check.log` (교체 전 새 DB):
  - 299자료 재청킹 = DB
  - 인접 겹침 150자 27,631/27,631, 최대 길이 800
  - 목차 제목·점선 목차·퀴즈 줄·장 목차가 든 청크 0
- `verify_baseline_db.log/.json` ALL PASS:
  - 스냅샷 = DB
  - exact Top-5 = 전수 cosine (학칙·외부 각 135/135), 점수 내림차순
  - 라우팅 135/135
  - 읽기 전후 segment 파일 불변
- `verify_release.json` PASS (기준 `ext-cf9654f6f8`):
  - DB = manifest = 스냅샷 = 27,930
  - 바꾸지 않은 자료의 24,296청크는 본문·벡터가 이전 릴리스와 같다
  - 자기 검색 200/200, 제외 자료 0
- `corpus.py audit` PASS 25 / FAIL 0 / NEEDS REVIEW 9
