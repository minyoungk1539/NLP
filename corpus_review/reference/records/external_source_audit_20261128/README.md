# 외부 코퍼스 출처 기록 점검

2026-11-28 로컬 보존 자료 기준. [문서별 점검표](sources_by_release.csv)는 릴리스별 한 문서당 한 행이며 총 975행, 고유 문서 339건이다. 수업 제공 학칙은 외부 자료 집계에서 제외했다.

| 릴리스 | 스냅샷 | 문서 / 청크 | 등록 원본·인덱싱 입력·로컬 공유 준비본의 해시 일치 | 수집일에 실제 요청 기록이 있음 | CALI 수집일이 공지 기록과 일치 | 수집일 직접 근거 미확인 |
|---|---|---:|---:|---:|---:|---:|
| v1 | `ext-d61ec9ca52` | 299 / 27,930 | 299/299 | 283 | 3 | 13 |
| v2-A | `ext-7f5a4fe828` | 337 / 34,223 | 337/337 | 321 | 3 | 13 |
| v2-B | `ext-cc66776e95` | 339 / 49,927 | 339/339 | 323 | 3 | 13 |

## 확인된 기록

- 릴리스 구성은 스냅샷의 `meta.json`과 전체 `chunks.jsonl`을 대조했다. 원본 경로는 `source_id`와 SHA-256으로 `source_versions.csv`에서 찾았다. 제목·원본 URL·기록 수집일·라이선스 URL·원본 해시가 스냅샷과 현행 Manifest에서 모두 일치했다. 모든 문서에 문서명, 저자·제공 기관 필드, 라이선스 명칭·버전·조건, 문서 판별 권리 검토 8항목이 있다. 위키의 저자는 기여자 집단 및 문서 역사로 기록되어 있다. 권리 검토 건수는 기존 기록의 존재를 뜻하며, 새 권리 판정을 수행하지 않았다. [릴리스 목록](../../corpus/releases.csv) · [Manifest](../../corpus/source_manifest.csv) · [원본 버전 기록](../../corpus/source_versions.csv) · [권리 검토표](../../corpus/rights_audit.csv)
- 원본은 `corpus/raw_sources/wikipedia/`와 `corpus/raw_sources/files/`에 있다. 일부 v2 HTML 파일은 확장자만 `.html.txt`로 저장되었다. 전처리 산출물이 별도로 기록된 행은 파일 해시를 확인했다. 세 릴리스에 공통인 위키 109문서는 스냅샷에 별도 가공 파일 경로가 비어 있으며, 저장된 원본 입력의 해시가 인덱싱 입력 해시와 일치했다. 청킹은 800자·150자 겹침·650자 stride다. Collection 이름은 모두 `external_corpus`이고 DB별 ID는 SQLite에서 읽기 전용으로 읽어 점검표에 기록했다. [전처리 및 등록 코드](../corpus_build/scripts/add_v7.py) · [스냅샷](../../corpus/index_snapshots)
- 위키 수집·등록 코드와 API 응답에 요청 URL 및 수집 시각이 보존되어 있다. 교재·법령은 역사적 수집·등록 코드, 후보 다운로드 로그, 원본·권리 메타데이터가 여러 폴더에 흩어져 있다. v1은 순수 청킹 재구축과 이후 목차·연습 상자 제거 당시의 임베딩·동기화·검증 로그가 있다. v2-A·v2-B는 추가 등록 보고서와 각 DB의 임베딩·동기화·검증 기록이 있다. 일부 역사적 스크립트는 당시 후보 경로를 참조하므로 재실행 가능성까지 확인한 것은 아니다. [위키 수집 코드](../../rag/wiki_builder.py) · [기존 기록 위치 안내](../README.md) · [과거 수집 스크립트](../corpus_build/scripts) · [v1 최종 구축 기록](../toc_exercise_fix_20261126) · [v2 등록 보고](../corpus_build/corpus_v7) · [v2 DB 구축 기록](../corpus_v2_build_20261127)
- 실제 수집일 대조에는 위키 원본 JSON의 `retrieved_at` 또는 성공 다운로드 로그의 시각을 사용했다. 다운로드 로그는 SHA-256이 같거나, 기록에 SHA-256이 없을 경우 등록 URL과 로컬 원본 바이트 수가 모두 일치하는 항목을 연결했다. 현행 Manifest의 날짜는 v1 공통 299건이 2026-11-24, v2에서 추가된 40건이 2026-11-27이다. [문서별 근거](sources_by_release.csv)
- 현재 로컬 `UPLOAD_MANIFEST.csv`는 v2-B 339건을 담고 있다. v1과 v2-A 자료도 그 안에 모두 있다. 따라서 최종 선택이 v1이면 준비본에 40건, v2-A이면 2건이 더 들어 있다. 루트 README에는 사용 안내와 Manifest 참조가 있지만 클라우드 링크는 비어 있다. 점검한 로컬 기록에서 실제 업로드를 확인할 증빙이나 채점자 공유 링크를 찾지 못했다. [로컬 공유 목록](../../corpus/upload/UPLOAD_MANIFEST.csv) · [루트 README](../../README.md#7-외부-자료-corpus와-라이선스)

## 기존 기록에서 복구 가능한 정보

- American Yawp의 11·16·23·29장은 기존 URL이 리디렉션된다. 당시 로그에 기록된 최종 성공 URL을 점검표의 `fetch_redirect_urls`에 보존했다. 원래 요청 URL도 남겼으며 Manifest를 변경하지 않았다. [수집 로그](../../corpus/rights_evidence/v7/_fetch_log.jsonl)
- CALI 3건의 Pressbooks 수집 시각은 각 저작권 공지 기록 첫 줄에 남아 있다. 점검표에서는 `pressbooks_notice_matches`로 표시했다. README에 문서별 수집 근거, 리디렉션, 릴리스별 목록을 반영할 때 점검표에서 추적할 수 있다. [CALI 권리·수집 기록](../../corpus/rights_evidence/specialist_v4)

## 현재 보존 기록으로 확정하거나 복구할 수 없는 정보

- 세 릴리스 공통의 Explorations 11건과 Rebus Ethics·Mind 2건은 날짜가 Manifest·버전 기록·스냅샷에 있다. 판권 추출이나 라이선스 확인 기록도 같은 날 남았지만, 해당 원본의 실제 다운로드 일시를 직접 기록한 자료는 찾지 못했다. 등록값을 그대로 인용했고 `manifest_and_snapshot_only`로 표시했다. 추출일·권리 검토일을 수집일로 대체하지 않았다. [문서별 보조 근거](sources_by_release.csv)
- CALI 3건의 등록 원본은 선별한 Pressbooks 장 본문을 이어 붙인 TXT다. 등록 TXT, 장 선별 기록, 일부 API 메타데이터와 공지는 있으나 전체 장별 원본 API 응답 세트는 찾지 못했다. CALI 약관 또한 사용자 열람 기록이 있으며 약관 원문 사본은 없다. TXT 묶음으로 과제의 원본 제출 요건을 충족하는지 팀·TA 확인이 필요하다. [등록 코드](../corpus_build/scripts/add_cali_v4b.py) · [장 선별 기록](../corpus_build/candidate_probe_v4/cali_chapter_plan_final.json) · [약관 검토 기록](../../corpus/rights_evidence/specialist_v4/rereview_20261124.md)
- 기존 클라우드 주소와 채점자 접근 상태는 로컬 파일로 복구하거나 확인할 수 없다. 사용자의 업로드 기록 또는 실제 공유 링크가 필요하다.

## 제출 전 확인 사항

1. 최종 실험에 실제 사용한 릴리스와 Collection을 확정하고, 그 릴리스 기준으로 공유 파일 목록과 해시를 대조한다. CALI 원본 범위, 날짜 근거가 제한된 13건, 기존 감사의 자료 선정·권리 검토 항목을 확인한다.
2. 사용자가 원본을 올린 뒤 채점자가 링크로 열람·다운로드할 수 있는지 확인한다. 루트 README에 실제 공유 링크와 최종 릴리스의 문서별 원본 URL·수집 날짜 목록을 반영하고, 근거가 제한된 항목을 표시한다. 표기 조건과 권리 고지도 함께 대조한다.
3. 과제 PDF 2–3쪽과 README·제출 ZIP을 대조한다. 실행 코드와 로컬 모듈, 재현 문서·임베딩·인덱스, 사용 의존성 버전, 영어 발표 자료를 확인하고 자격 증명은 제외한다. [과제 원문](../../docs/NLP___RAG_Project.pdf)

이번 작업은 로컬 읽기와 점검 문서·상시 지침 작성으로 진행했다. 외부 재수집, 클라우드 업로드, Manifest·코퍼스·검색 인덱스 변경, RAG 실험은 수행하지 않았다.
