# 외부 Corpus 검토 패키지 (v1 · v2-A · v2-B)

**목적:** 성능 비교가 아니라, 외부 자료를 어떤 기준으로 수집·구축했는지 팀이 검증하기 위한 자료입니다. 2026-12-03에 **기존 기록·원본 파일·인덱스 스냅샷만 읽어** 생성했습니다(새 크롤링·API 호출·Corpus 수정 없음).

- 확인 수준 표시: **VERIFIED**(요청 로그·원본·해시·스냅샷으로 직접 확인) / **UNVERIFIED**(등록값만 있거나 근거를 찾지 못함). 등록값만 있는 항목을 확인된 것으로 적지 않았습니다.
- 학칙(`ewha.pdf`)은 수업 제공 자료라 외부 자료 목록에서 제외합니다.

## 폴더 구성
| 경로 | 내용 |
|---|---|
| `CORPUS_REVIEW_README.md` | 이 문서 (기준·과정·구축·검토 방법) |
| `version_diff.md` | 세 버전의 차이 |
| `compliance_check.md` | 과제 PDF 조건 점검 (PASS / FAIL / UNVERIFIED) |
| `v1/`, `v2a/`, `v2b/` | `source_manifest.csv`, `collection_log.jsonl`, `inclusion_exclusion.csv`, `build_config.json` |
| `raw/` | 공개 저장소에 올릴 수 있다고 판단한 원본 **315개**(39.1 MB). 버전별 manifest의 `repo_raw_path`가 연결 |
| `all_fetch_attempts.jsonl` | 남아 있는 모든 다운로드 요청 기록(실패·제외 후보 포함) |
| `wikipedia_seed_requests.jsonl` | 위키백과 씨앗 목록 API 요청 기록 |
| `reference/` | 당시 원문 기록·검토표·구축 코드 사본(개인 이름은 `(팀원)`으로 가림) |
| `package_summary.json` | 이 문서의 숫자 근거 |

## 팀 검토 방법
1. `compliance_check.md`의 **UNVERIFIED** 항목부터 확인합니다.
2. 버전별 `source_manifest.csv`에서 자료의 URL, 수집일 근거(`retrieval_date_evidence`), 라이선스 근거를 확인합니다.
3. `inclusion_exclusion.csv`에서 포함·제외 판단 사유를 확인합니다.
4. `collection_log.jsonl`에서 요청 파라미터·성공·실패 기록을 확인합니다.
5. 원본을 대조할 때는 `repo_raw_path`의 파일 SHA-256이 `raw_sha256`과 같은지 확인합니다(생성 시점에 모든 로컬 원본 해시 일치 확인).

## 1. 수집 기준 (기존 기록에서 확인)
**포함 조건** (`reference/corpus` 문서와 `docs/DB_구축_규칙_외부자료관리.md`의 요약)
- 권리 8항목(열람, 로컬 저장·인덱싱, 추출·청킹, RAG·AI 이용 제한, 원본 재공유, 가공본 공유, 저작자 표시·비상업·동일조건, 이미지 등 별도 권리)을 검토해 **approved**인 자료만 인덱싱.
- 원 출처 URL·수집 날짜가 있고 원본 재공유가 가능해야 approved.
- 위키백과는 `rights_policy.json` 승인(서명 oesnooy, 2026-11-24, "운영 결정, 법적 이용 허락 아님") 후, 문서별 API 응답의 라이선스가 정책과 같을 때만.

**제외 조건**
- 라이선스 미확인, RAG·재배포 권한 불명, AI 이용 조건 불명(OpenStax 12권 + American Government 4e는 HOLD).
- 위키백과의 긴 인용·외부 도입 텍스트 틀(제3자 저작물)이 있는 문서(인용 제거 가공으로 일부 재승인, 제거하고도 기준을 넘으면 최종 제외).
- 평가 문항과 8단어 연속 겹침, 정답표·문항 형식(answer key, (A)~(D) 묶음 등).
- 자동 요청 차단(403) 사이트는 우회하지 않음.

**실제 제외 사례** (v2-B 기준, 활성에 없는 Manifest 항목 113건)

| 제외 사유 | 건수 | 실제 사례 |
|---|---|---|
| 위키백과 최종 제외: 긴 인용·판정 불가 인용 틀 | 95 | wiki-22921: 최종 제외 (자동 검토로 권리 근거 확보 불가): 긴 인용(774자)<br>wiki-448370: 최종 제외 (자동 검토로 권리 근거 확보 불가): 긴 인용(636자); 긴 인용(1308자); 긴 인용(646자); 제외할 인용 합계가 본문의 5.1% (>5%) |
| OpenStax 보류(HOLD, `corpus/hold_locks.json`): 사용자 승인 전 해제 불가 | 12 | openstax-psychology-2e, openstax-intro-philosophy, openstax-business-law-i-2e, openstax-accounting-v1, openstax-management, openstax-marketing, openstax-intro-anthropology, openstax-us-history, openstax-world-history-v1, openstax-world-history-v2, openstax-lifespan-development, openstax-principles-of-finance-2e |
| 평가 문항 겹침·정답 형식 검사에 걸려 제거 | 6 | openstax-american-government-4e: 가공본에도 남음: ['M-HIS-04746', 'M-HIS-04746'] (원본 파일은 raw_sources/에 그대로 보관)<br>cali-robson-liberty: 가공본에도 남음: ['M-HIS-05045', 'M-HIS-05045', 'M-HIS-05017'] (원본 파일은 raw_sources/에 그대로 보관)<br>bccampus-principles-social-psych-intl: 가공본에도 남음: ['정답 표기 문구'] (원본 파일은 raw_sources/에 그대로 보관)<br>us-federal-rules-of-civil-procedure-2025: 가공본에도 남음: ['객관식 선택지 묶음 (A)~(D)'] (원본 파일은 raw_sources/에 그대로 보관)<br>stangor-social-psychology-principles-v1: 가공본에도 남음: ['정답 표기 문구'] (원본 파일은 raw_sources/에 그대로 보관)<br>vancleave-logic-critical-thinking-v14: 가공본에도 남음: ['M-PHI-10952', 'M-PHI-10952', 'M-PHI-10861', 'answer key 문구'] (원본 파일은 raw_sources/에 그대로 보관) |

(Manifest의 사유 열은 일부 일반 문구라, 3행은 changelog 이력을 옮겼습니다. `M-…`는 겹친 평가 문항의 ID이며 문항 내용은 넣지 않았습니다.)

후보 검토표의 제외 판정은 `reference/corpus/review/candidates_v4~v7_*.csv`에 있습니다.

**신뢰성·접근성·라이선스 확인 방법**
- 출처: 공식 대학 저장소(eCampusOntario), 저자·출판사 공식 링크, 정부기관(GovInfo, National Archives), 학회(AAA), 위키백과 공식 API.
- 접근성: robots.txt·약관 확인, 차단 시 중단(확장 지침 `reference/corpus/review/corpus_expansion_guide.md` 3절).
- 라이선스: 판권 쪽·저장소 표기·약관 사본을 `corpus/rights_evidence/`(저장소 미포함, 로컬)에 보관. CALI는 약관 원문 사본이 없고 사용자 열람 기록만 있음 → **UNVERIFIED**.

**중복·판본 처리**
- 원본 SHA-256으로 중복 거부, 위키 문서는 revid가 판, 파일은 파일 해시·판 표기. 같은 source_id의 새 파일은 새 판 기록(이전 판 보존).
- 확장(v2)에서는 기존 Corpus와 13-gram 겹침 검사(`records/corpus_build/corpus_v7/README.md`).

**분야별 수집 기준**
- 위키백과: `Wikipedia:Vital articles Level 4`의 분야 목록 링크에서만 선정(씨앗 판 고정, 평가 문항을 보지 않음). 분야 quota는 `reference/corpus/selection/wiki_seed_plan.json`(Psych 40, Law 40, Business 40, Philosophy 40, History/Anthropology 45). 문서별 시도 결과 `wiki_selection_log.csv`(369회 시도: 추가 즉시 approved 188, pending 181. 이후 인용 제거 재검토를 거쳐 Manifest 기준 활성 274, 최종 제외 95).
- 교재·원사: v1은 분야 핵심 개념을 폭넓게 다루는 교재(Manifest `selection_basis`: "평가 문항과 무관"). **v2 확장(40건)은 `selection_basis`에 "2-B-1 Coverage Audit(= dev 문항 분석)에서 확인한 분야별 지식 깊이 부족을 분야 전체로 일반화해 만든 후보 목록(사용자가 ChatGPT로 1차 작성)"이라고 기록돼 있습니다.** 즉 **v2는 dev 분석의 영향을 받았습니다** — 과적합·부정 소지 판단이 필요합니다(감사 항목 "평가 문항을 보고 고른 자료" NEEDS REVIEW).

## 2. 수집 과정과 API 기록
| 방법 | 대상 | API / Endpoint | 주요 파라미터 | 기록 상태 |
|---|---|---|---|---|
| API | 위키백과 274문서 | MediaWiki Action API `https://en.wikipedia.org/w/api.php` | action=query, prop=extracts\|revisions\|info, explaintext=1, redirects=1, rvprop=ids\|timestamp, meta=siteinfo(rightsinfo), format=json; 틀 목록 action=query, prop=templates, tlnamespace=10 | VERIFIED: 원본 JSON에 요청 URL·수집 시각. 모든 요청 URL이 api.php로 시작: True |
| API | 위키 씨앗 목록 | 같은 API | action=parse, prop=wikitext\|revid | VERIFIED (`wikipedia_seed_requests.jsonl`) |
| API | CALI 3권 | Pressbooks REST API `…lawbooks.cali.org/wp-json/pressbooks/v2/` | metadata·front-matter·chapters 등 | 요청 로그 VERIFIED. **외부 API 승인 기록 없음 → UNVERIFIED** |
| URL 내보내기 | Brooks 3권 | Google Docs `…/export?format=txt` | format=txt | 요청 로그 있음. 승인 대상 여부 UNVERIFIED |
| 직접 다운로드 | 교재 PDF·HTML, 법령, NARA, Yawp | HTTP GET (API 아님) | URL의 쿼리(sequence, isAllowed) | 대부분 로그 있음; Explorations 11, Rebus Ethics·Mind 2건은 다운로드 시각 근거 없음(UNVERIFIED) |

- 요청 실패(남은 로그): {'HTTP Error 403: Forbidden': 26, 'HTTP Error 429: Too Many Requests': 1, 'HTTP Error 404: Not Found': 1, 'HTTP Error 401: Unauthorized': 1} (총 성공 154, 리디렉션 4). 위키 API의 재시도 기록은 남아 있지 않습니다(UNVERIFIED). 임베딩 429 재시도는 v2-a 2회·v2-b 8회(`records/corpus_v2_build_20261127/README.md`).
- American Yawp 11·16·23·29장은 URL이 리디렉션되었고 최종 URL이 `all_fetch_attempts.jsonl`의 status에 남아 있습니다.
- 수집 로그의 UNVERIFIED 항목 수: v1 13, v2-A 13, v2-B 13.
- 원본 파일 경로: 로컬 `corpus/raw_sources/…`(Manifest `local_raw_path`). 저장소에 올린 원본은 `repo_raw_path`.
- API 키·연락처(`.env`)는 어떤 파일에도 넣지 않았습니다.

## 3. 세 버전 비교
| 버전 | Corpus ID | 문서 | 청크 | 위키 | 분야별 문서 | 원본 해시 일치 | 저장소에 원본 포함 |
|---|---|---|---|---|---|---|---|
| v1 | ext-d61ec9ca52 | 299 | 27,930 | 274 | Psychology 56, History/Anthropology 77, Law 57, Business/Accounting 61, Philosophy 48 | 299 | 279 |
| v2-A | ext-7f5a4fe828 | 337 | 34,223 | 274 | History/Anthropology 108, Psychology 58, Business/Accounting 62, Law 60, Philosophy 49 | 337 | 313 |
| v2-B | ext-cc66776e95 | 339 | 49,927 | 274 | History/Anthropology 108, Psychology 58, Business/Accounting 62, Law 62, Philosophy 49 | 339 | 315 |

라이선스별 문서 수: v1 — CC BY-NC-SA 3.0 3, CC BY-NC-SA 4.0 5, CC BY-NC 4.0 12, CC BY 4.0 3, CC BY-SA 4.0 275, Public Domain 17 U.S.C. §105 1; v2-A — CC BY-SA 4.0 305, CC BY-NC-SA 3.0 3, CC BY-NC 4.0 13, CC BY-NC-SA 4.0 8, CC BY 4.0 4, Public Domain 17 U.S.C. §105 4; v2-B — CC BY-SA 4.0 305, CC BY-NC-SA 3.0 3, CC BY-NC 4.0 13, CC BY-NC-SA 4.0 8, CC BY 4.0 4, Public Domain 17 U.S.C. §105 6

전체 원본 자료 목록은 버전별 `source_manifest.csv`, 버전 간 추가·삭제·변경은 `version_diff.md`를 보세요. 원본·manifest 위치: 이 패키지의 `v*/source_manifest.csv`, 로컬 원본 `corpus/raw_sources/`, 로컬 전체 manifest `corpus/source_manifest.csv`(저장소 미포함, 필요한 열은 패키지에 옮김).

## 4. 구축 과정
- **파싱:** 위키 = API의 explaintext(HTML 파싱 없음). PDF = PyMuPDF 계열(`pdf-outline-v1/v2*`, `pdf-v6*` 규칙: 책갈피 기준으로 앞부분·연습·해답·색인·목차 제외). HTML = Pressbooks(`pressbooks-html-v1/v2`, `pressbooks-export-html-v1`), Yawp(`yawp-html-v1`: 본문만, Primary Sources 이후 제외), NARA(`nara-html-v1`). 문서별 규칙은 manifest의 `parser_rules`, 제외 원문은 로컬 `corpus/processed/*.json`.
- **전처리·제외:** 목차(점선 없는 목차 포함)·색인·연습문제·해답·퀴즈 상자 제외(원본은 유지).
- **청킹 (설정):** 순수 고정 길이 800자, 겹침 150, stride 650, 줄·문단 경계 무시.
- **청킹 (실제, 스냅샷 측정):**
| 버전 | 800자 청크 | 800자 미만(문서 끝) | 최소 | 최대 | 연속 청크 겹침 정확히 150자 |
|---|---|---|---|---|---|
| v1 | 27631 | 299 | 151 | 800 | 27631/27631 |
| v2-A | 33886 | 337 | 151 | 800 | 33886/33886 |
| v2-B | 49588 | 339 | 151 | 800 | 49588/49588 |

- **임베딩:** Upstage `solar-embedding-2-passage`(문서) / `solar-embedding-2-query`(질의), 1024차원. 설정 `normalize: none`은 "자체 L2 정규화를 하지 않음"이라는 뜻이고, **스냅샷에 저장된 벡터의 길이는 1.0(표본 2,000)** 입니다(Chroma cosine 컬렉션에서 꺼낸 값).
- **Vector DB:** chromadb 1.5.9, collection `external_corpus`, 거리 cosine. 실험 검색은 HNSW가 아니라 저장 벡터 **전수 cosine**(`ExactChromaIndex`).
- **설정 라벨과 구현의 차이:** Chroma 컬렉션 metadata의 `chunker`는 `fixed 800/150`로만 적혀 있어, 이전 줄 경계 방식과 구분되지 않습니다. 실제 구현은 위 순수 고정 길이입니다.
- **무결성 검증:** v1 `verify_baseline_db.py` ALL PASS(2026-12-03 재실행, 읽기 전용), v2-A·v2-B `verify_release_*.json` PASS(스냅샷 = DB, NaN 0, 질의 자기검색 300/300, 기존 청크 변경 0). 이 패키지 생성 시 원본 해시 전부 일치.

## 원본 파일 공개 범위
- `raw/`에는 **CC BY, CC BY-SA(위키백과 API JSON 포함), Public Domain** 원본만 넣었습니다.
- **CC BY-NC / BY-NC-SA 교재와 CALI 자료는 공개 저장소에 넣지 않았습니다**(`repo_raw_excluded_reason`). 팀 클라우드 공유 대상인데 **클라우드 링크가 아직 없습니다(UNVERIFIED)**.
- 저작자 표시는 `reference/corpus/ATTRIBUTION.md`, 라이선스 고지는 `reference/corpus/LICENSE_NOTICE.md`.
- 청크 스냅샷·벡터·가공본 전체는 용량과 라이선스 때문에 넣지 않았습니다.
- **확인 필요:** 팀 공개 레포의 Release `chromed_v1_v2-a/b`(Chroma DB ZIP, `experiments/dev-v1-114/README.md`에 링크)는 이 패키지가 만든 것이 아닙니다. DB에는 청크 본문이 들어가므로 NC·CALI 자료가 공개 재배포되고 있을 수 있습니다. ZIP 내용과 재배포 조건은 확인하지 않았습니다(UNVERIFIED).
