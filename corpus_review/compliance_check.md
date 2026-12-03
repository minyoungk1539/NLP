# 과제 규정 준수 점검 (기준: `docs/NLP___RAG_Project.pdf` p.2)

표시: **PASS**(기록·파일로 확인) / **UNVERIFIED**(확인 불가·근거 부족) / **FAIL**(위반 확인). 이 점검은 법률 검토가 아닙니다. 불확실한 항목은 PASS로 처리하지 않았습니다.

| # | 과제 조건 | 판정 | 근거와 남은 문제 |
|---|---|---|---|
| 1 | 외부 자료는 합법적으로 접근 가능 | **UNVERIFIED** | 활성 자료 모두 Manifest에 approved·라이선스 기록(VERIFIED: 기록 존재). CALI 약관 원문 사본 없음, 자료별 법적 판단은 하지 않음 |
| 2 | 채점자가 재현 가능 | **UNVERIFIED** | 원본 339/339개 해시 일치(VERIFIED), 스냅샷 복원 PASS(감사). 일부 수집 스크립트의 재실행 가능성은 미확인, 재임베딩 벡터 동일성 미보장. CALI는 등록 원본이 장 본문을 이어 붙인 TXT이고 장별 원본 API 응답 전체가 없음 |
| 3 | Wikipedia는 지정 API만 | **PASS** (Corpus에 한함) | 활성 위키 274문서의 원본 JSON 요청 URL이 모두 `https://en.wikipedia.org/w/api.php`로 시작. 코드 `reference/rag/corpus_manager.py`. 팀원 캐시 `data/wiki_raw/`는 활성 Corpus에 미포함(감사: 평가 문항 기반 검색으로 모은 자료) |
| 4 | 그 밖의 외부 API는 TA 사전 승인 | **UNVERIFIED** | CALI의 **Pressbooks REST API(wp-json)** 호출 기록이 있으나 TA 승인 기록 없음. Brooks의 Google Docs export URL, 파일 다운로드의 해당 여부도 확인 필요. 라이선스 근거 페이지 읽기만 한 요청 포함 |
| 5 | 청킹 전 원본 파일 보존 | **PASS** (로컬) | Manifest·판 기록의 원본이 모두 있고 SHA-256 일치(v1 299/299, v2-A 337/337, v2-B 339/339) |
| 6 | 원본 URL 기록 | **PASS** | 활성 자료 전부 `original_url` 기록 |
| 7 | 수집 날짜 기록 | **UNVERIFIED** | 날짜 필드는 전부 있으나 13건(Explorations 11, Rebus Ethics·Mind)은 직접 근거 없음. CALI 3건은 공지 기록 근거 |
| 8 | 벤치마크 덤프·정답표·평가 QA 자료 미포함 | **UNVERIFIED** | 자동 검사 PASS(8단어 연속 겹침 0, 정답 형식 0; 2026-11-27 감사). 자동 검사는 바꿔 쓴 해설 등을 못 잡고 사람 검토 미완. **v2 자료 40건은 dev 분석(2-B-1)을 계기로 선정** → 부정·과적합 소지 판단 필요. v2-B 헌법 전문 3% 겹침(사용자 검토 승인) |
| 9 | 원본을 클라우드에 올리고 README에 링크 | **UNVERIFIED** | **원본 파일**의 클라우드 링크 없음. 팀 레포 Release `chromed_v1_v2-a/b`에 Chroma DB ZIP 3개가 있으나(2026-11-30 게시, 목록만 확인·내용 미확인) 이는 인덱스라서 과제의 원본 업로드를 대신하지 않음. 로컬 `corpus/upload/`(v2-B 339개, 267MB) 준비만 됨. 최종 버전이 v1·v2-A면 목록 재대조 필요 |
| 10 | README에 원본 URL·수집 날짜 | **UNVERIFIED** | 로컬 `corpus/README.md`에는 자료별 목록이 있으나 제출용 루트 README에는 최종 목록·링크 미반영 |
| 11 | API 키·자격 증명 미포함 | **PASS** (이 패키지) | 생성 후 키·연락처·절대경로·개인 이름 검사를 통과(저장소 커밋 전 검사) |
| 12 | Upstage Embedding 2 / Document Parse만 | **PASS** | 외부 Corpus 임베딩은 solar-embedding-2. Document Parse는 수업 제공 ewha.pdf에만 사용 기록 |
| 13 | End-to-end 자동 RAG 서비스 금지 | **PASS** | 로컬 Chroma + 직접 구현 |

## 제출 전에 필요한 일 (우선순위)
1. 사용할 최종 버전 확정 → 그 버전의 원본 목록·해시 대조.
2. Pressbooks API·Google Docs export 사용에 대해 TA 확인(승인 없으면 해당 자료 처리 결정).
3. v2 확장 자료의 선정 방식(dev 분석 계기)이 허용되는지 확인.
4. 원본 클라우드 업로드(사용자) → README에 링크·URL·수집 날짜 반영 → 채점자 접근 확인.
5. 수집일 근거 없는 13건과 CALI 원본 범위·약관 확인.
6. 이미 공개된 Chroma DB Release ZIP의 내용(NC·CALI 본문 포함 여부)과 재배포 가능 여부 확인.
