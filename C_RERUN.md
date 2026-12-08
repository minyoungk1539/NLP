# Method 1 (C, `ys_repro`) 재실행 — TA 안내 반영 (2026-12-08)

TA 답변: Pressbooks REST API(CALI 법 교재)와 WordPress REST API(American Yawp)는 사용 불가.
그래서 외부 Corpus v1(`ext-d61ec9ca52`, 27,930청크)에서 해당 자료를 빼고 C를 다시 돌렸다.
American Yawp은 원래 Corpus v1에 0청크라 영향 없음.

코드와 문항은 `taehee/final`(165f575) 그대로: `ys_repro`, `data/dev/dev_mmlu_big2.csv`(500문항, 과목별 100).
제외한 청크만 빠지고 나머지 벡터는 그대로다(새 임베딩 호출 없음).
기존 파일은 하나도 수정하지 않았다. 추가 파일은 이 문서, `results/c_rerun/`, `scripts/export_ext_corpus_nocali*.py`뿐이다.

## 결과

| 버전 | 제외 | 남은 청크 | Law | Psych | Bus | Phil | Hist | MMLU |
|---|---|---|---|---|---|---|---|---|
| 발표 슬라이드 C | 없음 | 27,930 | 55 | 79 | 81 | 68 | 65 | 69.6% |
| `no_cali/` | CALI 3권 (2,185) | 25,745 | 61 | 78 | 83 | 69 | 65 | **71.2%** |
| `no_cali_no_brooks/` (1회차) | CALI 3권 + Brooks 3권 (5,115) | 22,815 | 64 | 86 | 85 | 74 | 64 | **74.6%** |
| `no_cali_no_brooks_r2/` (2회차) | 같음 | 22,815 | 63 | 80 | 81 | 66 | 62 | **70.4%** |

- 비용(문항당): 세 실행 모두 호출 약 2.4회(최대 3), 입력 약 3,800~3,920 / 출력 약 2,300~2,380 토큰.
- **같은 설정 2회 실행이 74.6% vs 70.4%** (새로 맞힘 17 / 새로 틀림 38, p=0.006, 답 일치 419/500).
  C는 실행마다 수 %p까지 흔들린다. CALI+Brooks 제외 2회 평균은 72.5%.
- no_cali 대비: 1회차 +36 / −19 (p≈0.03), 2회차 +29 / −33 (p=0.70) → Brooks를 뺀 효과는 확인되지 않는다.
- 따라서 C/D/E 사이 1~2%p 차이는 1회 실행으로 판별하기 어렵다.
- Brooks(Western Civilization, Google Docs 내보내기)가 TA 안내에 해당하는지는 아직 확인 중.
- `run/config.json`의 `ext_corpus` 설명 문자열은 코드에 고정된 값이라 27,930으로 찍힌다. 실제 청크 수는 위 표가 맞다.

## 파일 (`results/c_rerun/`)

- `*/answers_*.csv` — 제출 형식 답 (question_id, responses). 저장소 .gitignore가 responses*.csv를 막아서 이름을 바꿈
- `*/run/results.jsonl` — 문항별 정답 여부·검색 청크 id(`info.ext_retrieved`)·호출 수
- `*/run/calls.jsonl` — 모든 LLM 호출의 입력·출력·추론
- `scripts/export_ext_corpus_nocali.py`, `scripts/export_ext_corpus_nocali_nobrooks.py` — 제외 목록만 다른 Corpus 내보내기

## 재현 방법

```bash
git fetch origin
git checkout minyoung-c-rerun

# 0) 패키지와 API 키
pip install -r requirements.txt
cp .env.example .env                     # .env를 열어 UPSTAGE_API_KEY= 뒤에 본인 키 입력

# 1) 윤서 Chroma v1 받기 (EXPERIMENT_ys.md와 같음)
#    https://github.com/minyoungk1539/NLP/releases/tag/chromed_v1_v2-a%2Fb → chroma-v1.zip 압축 해제
pip install chromadb                     # 내보내기에만 필요

# 2) CALI를 뺀 인덱스 만들기 (index/ext_v1에 vectors.npy + chunks.jsonl)
mkdir -p index/ext_v1
python scripts/export_ext_corpus_nocali.py <압축 푼 폴더>/chroma_db index/ext_v1
#    → "total 27930 kept 25745 removed 2185 ..." 가 나오면 정상
#    Brooks까지 빼려면 export_ext_corpus_nocali_nobrooks.py (kept 22815)

# 3) 실행
python run.py --pipeline ys_repro --input data/dev/dev_mmlu_big2.csv --output c_nocali_big2.csv --workers 4
```

- 같은 설정이어도 실행마다 결과가 달라진다(temperature 0이어도 출력이 완전히 같지 않음). 위 2회차처럼 4%p 차이도 나왔다.
- `ys.py`는 `index/ext_v1` 경로만 읽는다(코드에 고정). 두 버전을 모두 돌릴 때는 버전마다 `index/ext_v1`에 내보내기를 다시 하거나,
  `index/ext_v1_nocali`, `index/ext_v1_nobrooks`처럼 따로 만들어 두고 실행 전에 쓸 폴더 이름을 `ext_v1`으로 바꾼다.
- chromadb가 원본 DB 폴더에 쓰기를 할 수 있으니 압축 푼 복사본으로 내보낸다.
