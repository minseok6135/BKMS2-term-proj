# efSearch=160 전체 카테고리 비교 — 32/33 부분 결과

**전체 실험의 최종 결과가 아닙니다.** 33개 대상 중 세 시드 검증을 마친
32개 카테고리의 결과를 보관한 고정 스냅샷입니다. Clothing_Shoes_and_Jewelry는
저장 용량 오류 후 검색을 복구 중이며, 이 카테고리는 평균과 상관계수에서
제외했습니다. 저장 시점의 상태는 `results_partial_32_20261119/category_status.csv`에 있습니다.

## 내 컴퓨터로 다운로드

- [결과 전체 ZIP](./rq1_ef160_partial_32_20261119.zip) — GitHub 파일 화면에서 **Download raw file**(다운로드 아이콘)을 누릅니다.
- [한국어 PDF](./results_partial_32_20261119/report_ko_partial.pdf) — 보고서도 같은 다운로드 아이콘으로 저장할 수 있습니다.
- [집계 CSV](./results_partial_32_20261119/category_summary.csv)
- [분포와 일치율 그래프](./results_partial_32_20261119/figures/le5_vs_filtered_overlap.png)
- [카탈로그 크기와 일치율 그래프](./results_partial_32_20261119/figures/catalog_size_vs_filtered_overlap.png)

저장소 전체는 GitHub의 **Code → Download ZIP**으로 내려받을 수도 있습니다.
이 저장소는 비공개이므로 열람 권한이 있는 GitHub 계정으로 로그인해야 합니다.

## 이 스냅샷의 결과

| 항목 | 값 |
|---|---:|
| 완료 카테고리 | 32 / 33 |
| 쿼리–카테고리 조합 | 228,254 |
| 사용자–학습시드 평가 건수 | 684,762 |
| 카테고리 동일 가중 평균 일치율 | 93.30% |
| 쿼리 수 가중 평균 일치율 | 92.49% |
| 5회 이하 아이템 비율과 Pearson r | +0.249 |
| log10(학습 카탈로그 크기)와 Pearson r | -0.785 |

공식 Amazon Reviews 2023 deduplicated 0-core rating-only 전체 데이터를
카테고리별로 사용했습니다. 사용자–아이템 중복은 가장 이른 timestamp를
유지하고, timestamp·아이템 ID 순으로 정렬했습니다. 고유 아이템 3개 이상
사용자마다 마지막 1개를 보류하고 앞 n−1개를 학습했습니다. 아이템 빈도,
rating, 5-core 필터는 적용하지 않았습니다.

BPR 64차원+아이템 편향, Adam 50 epochs, 학습 시드 42·43·44를 사용했습니다.
ANN은 HNSW M=32, efConstruction=40, efSearch=160입니다. ANN은 사용자별로
`min(학습 카탈로그 크기, 학습 이력 수+10)`개 후보를 요청했습니다.
두 방식 모두 이미 본 학습 아이템을 제외한 Top-10을 비교합니다.
지표는 `|ANN Top-10 ∩ Exact Top-10|/10`입니다.

이 결과는 검색 목록 일치율의 탐색적 관측 분석입니다. 카탈로그 크기,
사용자 이력, 임베딩 분포가 함께 달라지므로 빈도의 인과효과를 뜻하지 않습니다.
오차막대는 세 학습 시드의 표본 표준편차이며 신뢰구간이 아닙니다.
추천 정답에 대한 Recall·Precision·NDCG와 검색 속도는 이번 결과에 없습니다.

## 파일과 검증

- `config.json`: 실행에 사용한 동결 설정.
- `results_partial_32_20261119/`: 한국어 PDF·Markdown, 6개 CSV, PNG/SVG 그래프와 출처·검증 기록.
- `snapshot_manifest.json`: 업로드 스냅샷 범위와 파일별 SHA-256.
- `checksums.sha256`: 압축파일에 포함된 파일의 체크섬.
- `rq1_ef160_partial_32_20261119.zip.sha256`: 다운로드 ZIP의 체크섬.

원자료, 사용자 ID·ASIN 목록, CSR 배열, 사용자별 랭킹, 학습 모델, 검색 인덱스는
이 폴더와 ZIP에 포함하지 않았습니다. 출처 JSON에 연구 서버의 파일 경로와
해시는 보존했습니다. 이 폴더는 32개 결과의 보관용이며, 전체 33개가 독립 검산을
통과했다고 주장하지 않습니다. 그래프/PDF 생성 단계의 해시 확인 범위는 각
manifest와 `report_ko_partial.export.json`에 기록돼 있습니다.
