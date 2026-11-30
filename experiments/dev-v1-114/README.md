# Dev v1 · 114/135

**84.44% · 외부 68/88 + 학칙 46/47 · 2026-11-27 KST**

- 외부는 Raw-none 질의 생성 후 Corpus v1 Dense Top 5.
- 학칙은 질문과 전체 선택지로 Dense와 BM25를 검색하고 RRF로 통합한 Top 5.
- 공통 B-low 풀이에서 토큰 한도에 도달하고 답을 추출하지 못한 경우에만 `none`으로 한 번 복구.

[상세 파이프라인과 프롬프트](pipeline.md) · [요약 HTML](overview.html) · [상세 HTML](pipeline.html) · [참고 코드](reference_code/)

HTML은 파일을 내려받아 브라우저에서 열 수 있다.

## Chroma DB 다운로드 및 복원

팀 저장소에 로그인한 뒤 [Chroma DB 릴리스](https://github.com/minyoungk1539/NLP/releases/tag/chromed_v1_v2-a%2Fb)의 **Assets**에서 필요한 ZIP을 받는다. 114/135 실행에는 **v1**을 사용했다.

| Corpus | 다운로드할 파일 | 압축 해제 후 경로 |
| --- | --- | --- |
| v1 | `chroma-v1.zip` | `chroma_db/` |
| v2-a | `chroma-v2-a.zip` | `chroma_db_v2a/` |
| v2-b | `chroma-v2-b.zip` | `chroma_db_v2b/` |

ZIP을 별도 폴더에 풀고 표의 DB 디렉터리를 프로젝트 루트로 옮긴다. 동일 경로에 기존 DB가 있다면 먼저 백업한다. 각 DB는 외부 `external_corpus`와 학칙 `ewha_fixed800` 컬렉션을 포함한다. 문서별 출처와 라이선스는 ZIP에 동봉되어 있다.
