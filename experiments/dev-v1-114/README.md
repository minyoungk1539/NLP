# Dev v1 · 114/135

**84.44% · 외부 68/88 + 학칙 46/47 · 2026-11-27 KST**

- 외부는 Raw-none 질의 생성 후 Corpus v1 Dense Top 5.
- 학칙은 질문과 전체 선택지로 Dense와 BM25를 검색하고 RRF로 통합한 Top 5.
- 공통 B-low 풀이에서 토큰 한도에 도달하고 답을 추출하지 못한 경우에만 `none`으로 한 번 복구.

[상세 파이프라인과 프롬프트](pipeline.md) · [요약 HTML](overview.html) · [상세 HTML](pipeline.html) · [참고 코드](reference_code/)

HTML은 파일을 내려받아 브라우저에서 열 수 있다.
