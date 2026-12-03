# Corpus 확장 지침 (2026-11-27 Corpus v2부터, 이후 확장에도 재사용)

## 1. 확장 방향: 범위(Coverage)와 깊이(Depth)

2-B-1 Coverage Audit(`results/exp2b1_coverage_audit_dev_v1/`)에서 분석 대상 33문항 중 26문항이 코퍼스 부족이었다. 문서 수보다 **지식의 깊이** 부족이 컸다. 확장할 때는 다음 방향을 우선한다.

| 지금 있는 것 | 보강할 것 |
|---|---|
| 개론서 | 세부 전공 교재 |
| 일반 개념·정의 | 하위 개념·세부 이론 |
| 이론 해설 | 학자별 주장·원전 |
| 법률 정의 | 적용 조건·예외·판례 |
| 일반 이론 | 사례·비교·실증 연구 |
| 개괄 역사 | 구체적 사건·연대·시대 맥락 |

같은 개념을 되풀이하는 개론서를 여러 권 넣지 않는다. 기존 코퍼스와 13-gram 겹침을 검사해 중복을 확인한다.

## 2. 분야별로 확인된 부족 지식 (2-B-1, 분야 단위로 일반화)

| 분야 | 부족 영역 |
|---|---|
| 역사·인류학 | 미국사(정치·헌정사, 정당사, 노예제·연방-주 관계, 20세기 시민권·안보 입법), 고고학, 선사시대, 생물인류학·인류 진화 |
| 철학 | 학자별 주장·원전, 윤리학 심화, 종교철학, 동양철학(자이나교·마니교 등), 비형식 논증 오류 |
| 법학 | 헌법(연방-주 관계, 통상조항), 민사소송(기판력), 계약법 심화(option contract, 신뢰), 국제법(무력 사용), 판례·적용 조건·예외 |
| 심리학 | 학습심리, 사회심리, 임상심리, 심리검사·심리측정, 실증 연구 |
| 경영 | 금융수학(파생상품·무차익), 재무관리, 기업윤리, 광고론·마케팅, 경영정보시스템 |

**금지:** 개별 Dev 문항의 정답을 확보하려는 맞춤 수집, 성능 결과에 맞춘 반복 수집. 선정 근거(selection_basis)는 사실대로 적고, 감사의 "평가 문항을 보고 고른 자료" 항목은 사용자·TA 판단으로 남긴다.

## 3. 저장소별 접근성·약관 (2026-11-27 확인)

| 저장소 | 상태 | 비고 |
|---|---|---|
| eCampusOntario Open Library (openlibrary-repo.ecampusontario.ca) | 사용 가능 | 약관 확인(v6, `corpus/rights_evidence/v6/eco_terms.html`). BCcampus·Rebus·Open SUNY 등 Pressbooks 책의 PDF가 많음. **robots.txt가 `/xmlui/discover`(검색)를 금지** → 항목 페이지(`/xmlui/handle/…`)와 파일(`/bitstream/…`)만 사용 |
| GovInfo, National Archives | 사용 가능 | 연방정부 저작물 = 공공 영역. archives.gov는 crawl-delay 10초 |
| americanyawp.com | 사용 가능 | CC BY-SA 4.0, 장 페이지 robots.txt 허용. 1판은 보관본(2026년 봄 갱신 중단) |
| GitHub 저장소(교재 원고) | 라이선스 확인 가능 | LaTeX·R Markdown·Quarto 원고 → 가공 규칙을 먼저 만들어야 함. 파일 목록 조회에 GitHub API를 쓰지 말고 일반 다운로드 주소 사용 |
| pressbooks.pub 계열(WSU·WTCS·MLPP·Rebus press) | 403 | 자동 요청 차단 — 우회하지 않음. eCampusOntario에 같은 책이 있는지 항목 페이지로 확인 |
| BCcampus (collection·pressbooks.bccampus.ca) | 약관 미확인 | 이용약관 페이지 403, robots.txt가 AI 크롤러를 명시적으로 차단 → 약관 확인 전 보류 |
| H2O Open Casebook (opencasebook.org) | 403·robots 제한 | 보류 |
| CALI (cali.org, lawbooks) | 403·연결 오류 | v4b에서 사용자가 약관을 브라우저로 확인한 이력 있음(사본 없음) |
| LibreTexts | 약관에 AI 조항 없음 | 전문 PDF가 `@api/deki` API 경로 → 외부 API 사용 여부 TA 확인 필요 |
| bepress Digital Commons (ETSU·GALILEO 등) | 제외 | v5에서 Elsevier 약관 기준으로 제외 |
| MIT OCW | 보류 | 약관에 AI 조항(비상업, AI 시스템 ShareAlike, 상업적 AI 적용 금지) — RAG·상용 API 해당 여부 해석 필요 |
| Flat World Knowledge 계열(저자명 삭제판, UMN·Saylor 개작) | 제외 | v5 기준 |
| Wikibooks·Wikisource | TA 확인 필요 | 위키백과는 api.php만 허용 규정. 다른 위키미디어 프로젝트 수집 방식은 별도 확인 |

## 4. 절차 (모든 확장에 동일 적용)

`records/corpus_build/scripts/add_v7.py`를 본보기로 한다.

1. 후보 1차 조사: 페이지 접근·robots.txt·표기 라이선스 기록 (`records/corpus_build/scripts/probe_v7.py`)
2. 원본 다운로드: 일반 User-Agent, 요청 간격, 차단 시 우회 금지, 모든 요청 `_fetch_log.jsonl` 기록
3. `CorpusManager.add_file`: 원본 보관·해시·중복·진실성 1차 검사
4. 가공: 목차·색인·연습·해답·참고문헌 제외(기존 규칙 또는 새 규칙, 원본은 그대로)
5. 평가 문항 8-gram 겹침·문항 형식 패턴 검사, 기존 Corpus 13-gram 중복 검사 → 걸리면 자동 제외(removed)
6. 권리 8개 항목 판정·근거 기록(`apply_rights`) → approved만 sync 대상
7. 유료 임베딩은 비용 보고·승인 후. 새 Corpus는 별도 버전(릴리스·스냅샷)으로 관리하고 Baseline DB는 바꾸지 않는다

## 5. 회차별 기록

| 회차 | 검토표 | 기록 |
|---|---|---|
| v4 | `corpus/review/candidates_v4_20261124.csv` | `records/HANDOFF_pre_v0_corpus_rights.md` 5b |
| v5 | `corpus/review/candidates_v5_20261124.csv` | 같은 문서 5d |
| v7 (Corpus v2) | `corpus/review/candidates_v7_20261127.csv` | `records/corpus_build/corpus_v7/README.md` |
