# 외부 자료 감사 보고서 (audit_report.md)

- 생성: 2026-11-27T03:27:15+0900 · `python scripts/corpus.py audit` (임베딩·LLM API 호출 0회)
- 현재 Corpus 버전: `ext-cc66776e95` · 컬렉션 `external_corpus` · DB `chroma_db_v2b`
- 외부 자료 452개 (활성 339, 검토 대기 0, 보류 12, 삭제 101)
- 결과: PASS 25 · FAIL 0 · NEEDS REVIEW 9

자동 검사는 모든 부정 자료·저작권 문제를 잡을 수 없다. NEEDS REVIEW는 사람이 확인해야 하는 항목이다.


## A 무결성

| 항목 | 결과 | 설명 |
|---|---|---|
| Manifest·판 기록의 원본 파일이 모두 있음 | **PASS** | 현재 454행 + 판 기록 452개 모두 존재 (삭제·교체된 자료의 원본 포함) |
| 원본 해시가 기록과 일치 | **PASS** | 모두 일치 |
| 활성 Corpus(Chroma)와 Manifest 활성 목록 일치 | **PASS** | Chroma 339개 / Manifest 활성 339개 |
| 모든 청크가 source_id·판과 연결, 청크 수 일치 | **PASS** | 청크 49927개 모두 연결 |
| Manifest에 없는 원본 파일 없음 | **PASS** | 없음 |
| 수업 제공 ewha.pdf ↔ 학칙 인덱스 일치 | **PASS** | index ewha_fixed800 원본 해시 일치, Chroma ewha_fixed800 없음 |

## B 진실성

| 항목 | 결과 | 설명 |
|---|---|---|
| 활성 Corpus와 평가 문항(dev·test 샘플) 겹침 — 문제 덤프·문항-정답 쌍 자동 검사 | **PASS** | 활성 텍스트 50266개, 평가 문항 845개와 8단어 연속 겹침 0건 |
| 진실성 표시를 검토 완료한 활성 자료 | **PASS** | ['magnus-forallx↔M-PHI-10861', 'magnus-forallx↔M-PHI-10952', 'nara-constitution-transcript↔M-HIS-04746', 'openstax-accounting-v1:answer key 문구', 'openstax-accounting-v1:객관식 선택지 묶음 (A)~(D)', 'openstax-business-law-i-2e:answer key 문구'] — 검토 기록(Manifest rights_basis의 '진실성 검토')으로 오탐 확인됨 |
| 최종 제외 자료 원본의 평가 문항 겹침·패턴 (Corpus·업로드에 없음) | **PASS** | ['bccampus-principles-social-psych-intl:정답 표기 문구', 'cali-robson-liberty↔M-HIS-05017', 'cali-robson-liberty↔M-HIS-05045', 'openstax-american-government-4e:answer key 문구'] — raw_sources/에 감사 기록용으로만 보관 |
| 보류·검토 대기 원본의 평가 문항 겹침 (Corpus·업로드에는 없음) | **PASS** | 없음 |
| 정답표·문항 형식 패턴 (answer key, [ANSWER], (A)~(D) 묶음, MMLU 등) | **PASS** | 발견 0건 |
| 평가 파일이 원본·업로드 폴더에 없음 | **PASS** | 없음 |
| 출처 불명확·권리 검토 누락 자료 | **NEEDS REVIEW** | 검토 대기·보류 12개 (인덱싱 안 됨): ['openstax-psychology-2e', 'openstax-intro-philosophy', 'openstax-business-law-i-2e', 'openstax-accounting-v1', 'openstax-management'] |
| 평가 문항을 보고 고른 자료 | **NEEDS REVIEW** | ['openstax-lifespan-development', 'openstax-principles-of-finance-2e', 'openstax-american-government-4e', 'brooks-western-civ-v1', 'brooks-western-civ-v2', 'brooks-western-civ-v3', 'magnus-forallx', 'cali-said-torts-2d', 'cali-robson-liberty', 'cali-ristroph-criminal-law-2d', 'cali-verkerke-contracts-1', 'bccampus-intro-psych-1st-cdn', 'lyryx-intro-financial-accounting-2023a', 'ung-principles-managerial-accounting', 'rebus-intro-phil-ethics', 'rebus-intro-phil-mind', 'payne-intro-philosophy', 'bccampus-principles-social-psych-intl', 'us-federal-rules-of-evidence-2025', 'us-federal-rules-of-civil-procedure-2025', 'rebus-intro-phil-religion', 'welker-history-of-our-tribe-hominini', 'bourgeois-info-systems-business-2019', 'price-research-methods-psych-3am', 'cummings-abnormal-psychology', 'stangor-social-psychology-principles-v1', 'vancleave-logic-critical-thinking-v14', 'us-constitution-annotated-2022', 'nara-declaration-transcript', 'nara-constitution-transcript', 'nara-bill-of-rights-transcript', 'nara-amendments-11-27', 'american-yawp-ch01', 'american-yawp-ch02', 'american-yawp-ch03', 'american-yawp-ch04', 'american-yawp-ch05', 'american-yawp-ch06', 'american-yawp-ch07', 'american-yawp-ch08', 'american-yawp-ch09', 'american-yawp-ch10', 'american-yawp-ch11', 'american-yawp-ch12', 'american-yawp-ch13', 'american-yawp-ch14', 'american-yawp-ch15', 'american-yawp-ch16', 'american-yawp-ch17', 'american-yawp-ch18', 'american-yawp-ch19', 'american-yawp-ch20', 'american-yawp-ch21', 'american-yawp-ch22', 'american-yawp-ch23', 'american-yawp-ch24', 'american-yawp-ch25', 'american-yawp-ch26', 'american-yawp-ch27', 'american-yawp-ch28', 'american-yawp-ch29', 'american-yawp-ch30'] — 평가 문항 맞춤 수집은 과적합·부정 소지가 있어 사람·TA 판단 필요 |
| 자동 검사로 못 잡는 부정 자료 (바꿔 쓴 해설·정답 요약 등) | **NEEDS REVIEW** | 자동 검사는 모든 부정 자료를 잡지 못함 → 활성 자료를 사람이 훑어볼 것 |
| 팀원 위키 캐시 data/wiki_raw (이 도구 관리 밖, 활성 Corpus 아님) | **NEEDS REVIEW** | 감사함: 파일 374개(검색 결과 245, 도입부 129), 고유 문서 401개, 그대로 재사용 가능 0개, 평가 문항과 크게 겹침 0개 → review/wiki_raw_audit_*.csv. 평가 문항 기반 검색으로 모은 자료라 사용 여부는 사용자·TA 판단. 최종 시스템이 gen_wiki를 쓰면 이 원본도 업로드·README 기재·CC BY-SA 저작자 표시 대상 |

## C 저작권

| 항목 | 결과 | 설명 |
|---|---|---|
| 템플릿 없이 본문에 섞인 인용문 (잔여 위험) | **NEEDS REVIEW** | 인용·외부 도입 틀이 있는 문서는 제외했지만, 틀 없이 본문에 들어간 인용문은 자동 탐지 불가 → 사람이 표본 확인 |
| 프로젝트 코드 라이선스와 위키 콘텐츠 라이선스 구분 | **NEEDS REVIEW** | 코드 라이선스 미지정 (저장소에 LICENSE 없음 → 팀 결정). 위키 콘텐츠는 CC BY-SA 4.0으로 따로 고지 (corpus/LICENSE_NOTICE.md) |
| 활성 자료의 라이선스 확인 | **PASS** | 활성 339개 모두 approved·라이선스 기록 |
| 재배포 제한 자료가 활성 Corpus에 없음 (원본 클라우드 공유 가능) | **PASS** | 없음 |
| 저작자 표시 의무 기록 (ATTRIBUTION.md) | **PASS** | 활성 339개 모두 기재 |
| 권리 항목 '추가 확인 필요'가 남은 자료 | **PASS** | 없음 |
| 위키백과 정책 승인 상태 | **PASS** | enabled=True, 확인 필요 항목 없음, 서명 oesnooy (운영 결정, 법적 이용 허락 아님) 2026-11-24T09:52:58+0900 |
| 가공물(청크·인덱스) ShareAlike 고지 | **NEEDS REVIEW** | 최종 ZIP에 위키 텍스트가 든 인덱스가 들어가면 CC BY-SA 4.0 고지·ATTRIBUTION.md 동봉 필요 |
| Wikimedia User-Agent 정책 (연락처 포함) | **PASS** | 연락처 설정됨 (.env, 값은 기록하지 않음). 코드에 하드코딩하지 않음 |
| 클라우드 폴더 링크·채점자 접근 권한 | **NEEDS REVIEW** | README에 링크 미입력 |

## D 재현성

| 항목 | 결과 | 설명 |
|---|---|---|
| 패키지·버전 기록 | **PASS** | corpus/environment.json, corpus/requirements-corpus.txt (Python 3.12.2, chromadb 1.5.9) |
| 팀 requirements.txt에 chromadb | **PASS** | 포함 |
| 로컬 절대경로 의존 없음 (코드·Manifest) | **PASS** | rag/·scripts/·run.py·Manifest 모두 상대 경로 |
| 로컬 절대경로 없음 (로그·기록: records/·corpus/·README·HANDOFF·CLAUDE.md) | **PASS** | 없음 (rag.safe_log가 traceback 경로를 상대 경로로 바꿈) |
| 현재 Corpus의 임베딩 스냅샷 (API 없이 복원) | **PASS** | corpus/index_snapshots/ext-cc66776e95에서 빈 DB로 복원 49927개, 질의 20개 Top-5 점수가 현재 DB·전수 검색과 일치 True |
| 원본에서 다시 만들 때 새 임베딩 필요량 | **PASS** | 0청크 (모든 청크 벡터가 현재 DB·스냅샷에 있음 → API 없이 재구축) |
| API 키 없이 제출 준비 가능·키 유출 없음 | **PASS** | corpus/ 안에 키 없음; .env는 .gitignore에 있음; 이 감사·prepare-upload는 API 키 없이 실행됨 (임베딩·LLM 호출 0회) |
| 재임베딩 시 벡터 동일성 | **NEEDS REVIEW** | 같은 원본·설정이어도 API로 다시 임베딩하면 모델·API 버전에 따라 벡터가 달라질 수 있음 → 비교 실험은 index_snapshots/의 벡터로 복원해서 할 것 |
