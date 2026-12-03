# Corpus v2-a / v2-b 구축 기록 (2026-11-27)

| 버전 | corpus_version | DB 폴더 | 문서 | 청크 | 새 임베딩 | 비용 | 검증 |
|---|---|---|---|---|---|---|---|
| v1 (Baseline) | ext-d61ec9ca52 | chroma_db/ | 299 | 27,930 | — | — | verify_baseline_db ALL PASS |
| v2-a | ext-7f5a4fe828 | chroma_db_v2a/ | 337 | 34,223 | 6,293청크 · 197요청 · 1,116,314토큰 | $0.022326 | verify_release_v2a.json PASS (v1 27,930청크 변경 0) |
| v2-b | ext-cc66776e95 | chroma_db_v2b/ | 339 | 49,927 | 15,704청크 · 491요청 · 3,381,099토큰 | $0.067622 | verify_release_v2b.json PASS (v2-a 34,223청크 변경 0) |

분야별 (문서 / 청크): `version_comparison.json`
- v1: 경영 61/4,184 · 역사인류 77/8,604 · 법 57/5,147 · 철학 48/4,163 · 심리 56/5,832
- v2-a: 경영 62/4,769 · 역사인류 108/11,742 · 법 60/5,205 · 철학 49/4,634 · 심리 58/7,873
- v2-b: v2-a와 같고 법만 62/20,909 (CONAN 15,661 + 헌법 원문 43)

절차: `rebuild_corpus.py embed`(SDK 재시도 없음, 429는 60초 뒤 저장된 배치부터 이어서: v2-a 2회, v2-b 8회) → `rebuild_corpus.py sync --db <빈 폴더>`(공식 CorpusManager.sync, 미리 만든 벡터만) → `verify_corpus_release.py --db`.
v2-b의 CONAN·NARA 헌법 원문은 `records/corpus_build/scripts/approve_v7b.py`로 사용자 검토 결정(헌법 전문 인용 3% 겹침, 부정 자료 아님)을 기록해 승인했다.
v2-b 비용은 사전 추정($0.056)보다 높았다(CONAN의 판례 인용 표기로 글자당 토큰 증가). 상한 $0.07 이내.
manifest의 활성 표시는 v2-b 기준이다. 감사: `corpus.py --db chroma_db_v2b audit` PASS 25 / FAIL 0 / NEEDS REVIEW 9. 업로드 폴더 `corpus/upload/`(v2-b 원본 339개, 267MB) 준비 — 업로드는 사용자.

## 학칙 컬렉션 추가 (2026-11-27, 사용자 지시)

v2-a·v2-b는 v1에 자료를 더한 버전이므로 학칙도 들어 있어야 한다. 그런데 두 폴더에는 `external_corpus`만 있었다(실험 실행 때 학칙은 `chroma_db/`에서 읽음). 그래서 다음 순서로 학칙을 넣었다.

- 보존: `backup/chroma_db_v2a_before_ewha_copy_20261127-123652/`, `backup/chroma_db_v2b_before_ewha_copy_20261127-123652/` (원본과 `diff -rq` 동일 확인)
- 복사: `python scripts/copy_ewha_collection.py chroma_db_v2a chroma_db_v2b`. `chroma_db/ewha_fixed800` 75청크의 ID·벡터·본문·metadata·컬렉션 metadata를 그대로 옮겼다. HNSW sync_threshold = 75, API 0회
- 검증(`ewha_copy_20261127.json`) ALL PASS:
  - 학칙 ID·벡터(완전 일치)·본문·metadata가 원본과 같다
  - 질의 벡터 135개의 학칙 Top-5가 원본과 135/135 같다
  - 두 폴더의 `external_corpus`가 보존본과 ID·벡터·본문·metadata 모두 같다
  - `verify_baseline_db.py` ALL PASS (`chroma_db/` 불변)
  - v2-b 릴리스 재검증 PASS (`verify_release_v2b_after_ewha_copy.json`)
- 현재 구성: `chroma_db_v2a/` = ewha_fixed800 75 + external_corpus 34,223 / `chroma_db_v2b/` = ewha_fixed800 75 + external_corpus 49,927
