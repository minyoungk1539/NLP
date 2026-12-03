# 라이선스 고지 (LICENSE_NOTICE)

scripts/corpus.py가 자동으로 만든다. 프로젝트 코드의 라이선스와 외부 콘텐츠(위키백과)의 라이선스는 서로 다르다.

## 1. 무엇에 어떤 라이선스가 적용되나

| 대상 | 라이선스 |
|---|---|
| 프로젝트 코드 (run.py, rag/, scripts/ 등) | 미지정 — 저장소에 LICENSE 파일이 없음. 팀이 정할 사항이며, 이 고지는 코드에 적용되지 않음 |
| 수업 제공 ewha.pdf와 그 파생 인덱스 (index/ewha_*, chroma_db의 ewha_fixed800) | 수업 제공 자료 — 이 고지의 대상이 아님 |
| 위키백과 원본 API 응답 (corpus/raw_sources/wikipedia/, corpus/upload/wiki-*/) | CC BY-SA 4.0 (수정하지 않은 원본) |
| 위키백과 가공 텍스트 (chroma_db의 external_corpus 컬렉션, corpus/index_snapshots/*/chunks.jsonl) | CC BY-SA 4.0 (동일조건변경허락: 공유할 때 같은 라이선스로) |
| 위키백과 텍스트의 임베딩 벡터 (corpus/index_snapshots/*/vectors.npy, Chroma 내부) | 저작권상 지위를 확정할 수 없어 보수적으로 CC BY-SA 4.0 조건으로 취급 |

## 2. 위키백과 콘텐츠

- 출처: Wikipedia, The Free Encyclopedia (https://en.wikipedia.org). 수집: MediaWiki API https://en.wikipedia.org/w/api.php
- 라이선스: Creative Commons Attribution-ShareAlike 4.0 International (CC BY-SA 4.0), https://creativecommons.org/licenses/by-sa/4.0/
  위키백과 본문은 CC BY-SA 4.0과 GFDL 이중 라이선스이고 이용약관상 둘 중 하나만 따라도 된다. 이 프로젝트는 CC BY-SA 4.0을 따른다.
- 저작자 표시: 문서마다 원문 URL, 판 번호(revision), 편집 역사 URL(저자 목록)을 ATTRIBUTION.md에 적었다.
- 변경 사항: (1) API의 일반 텍스트 추출(explaintext)로 서식·이미지·표 구조가 빠짐 (2) 출처가 공유저작물로 확인되지 않은 인용 구간을
  " [quotation omitted] "로 바꿈 (기록: corpus/processed/*.json) (3) 800자 청크(150자 겹침)로 분할 (4) solar-embedding-2로 임베딩.
  원본 API 응답은 수정하지 않고 보관했다.
- 이 프로젝트는 위키백과·위키미디어 재단·저자들의 보증이나 후원을 받지 않았다.
- 인용문·외부 문헌 도입 틀이 있는 문서는 Corpus에서 빼서 검토 대상으로 남겼다. 틀 없이 본문에 섞인 인용문은 자동으로 걸러지지 않았을 수 있다.
- 현재 Corpus에 든 위키백과 문서: 274개 (목록: ATTRIBUTION.md)
