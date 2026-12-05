# BKMS2 국문 보고서 재현

Amazon Reviews 2023의 Health, Toys, Patio, Arts에서 상품 희소도와 검색·추천 성능을 비교한 실험이다. 이 폴더로 제출본 PDF 두 개를 다시 만들 수 있다. 원 리뷰에서 모델을 다시 학습하는 코드도 함께 제공한다.

## 국문 PDF 만들기

저장소를 복제하거나 제출 ZIP을 푼 후 이 README가 있는 폴더에서 실행한다. 확인 환경은 Linux, Python 3.10.12, ReportLab 3.6.8이다. 글꼴과 실측 집계를 함께 제공하므로 PDF 생성에는 원본 리뷰나 학습 모델이 필요하지 않다. ReportLab 3.6.8이 설치돼 있으면 첫 명령을 생략한다.

```bash
python3 -m pip install -r requirements.txt
python3 -B build_reports.py --output-dir 결과
python3 verify_reports.py 결과
```

`결과/`에 통합 보고서와 A4 한 장 요약을 저장한다. 마지막 명령은 각 PDF가 제출본과 바이트 단위로 같은지 SHA-256으로 확인한다. 원고나 수치를 고쳐 새 판을 만들면 해시도 달라진다.

## 표와 그래프의 원자료

| 확인하려는 내용 | 실측 집계 (`data/`) |
| --- | --- |
| 카테고리 선정, 예비 실험, 원 진행보고서 | `selection_census.csv`, `pilot_exact.csv`, `all_history_results/`, `baseline_reconciliation.csv` |
| 동일한 모델에서 탐색 폭 7개 비교 | `ef_unseen_by_seed.csv`, `ef_unseen_summary.csv` |
| 탐색 폭 160의 목록 일치율과 미래 리뷰 적중 | `ef160_comparison.csv`, `search_validation.csv`, `search_settings.csv` |
| 리뷰어 수에 따른 상품 회수율과 그래프 연결 | `ef160_recovery_by_degree.csv`, `reviewer_degree_thresholds.csv`, `reviewer_degree_detail.csv`, `hnsw_indegree.csv` |
| 같은 순위에서 유입 연결 수 구간을 맞추기 전후의 회수율 격차 (2.4절) | `link_study/observation/standardized.csv`, `strata.csv`, `link_bins.csv`, `baseline.csv` (모두 같은 폴더) |
| 표적 연결과 대조 연결을 차단했을 때 회수율 차이와 표적 방문 여부 (2.5절) | `link_study/intervention/group_summary.csv`, `group_contrast.csv`, `transitions.csv`, `graphs.csv` (모두 같은 폴더) |
| HNSW만 맞힌 상품과 공동 누락, 검색 가능한 정답 수 | `hnsw_only_cases.csv`, `diagnostics.csv`, `category_availability.csv`, `category_quality.csv`, `bpr_vs_popularity.csv` |
| 같은 사용자의 첫 5개 이력과 전체 이력 | `history_arms.csv`, `history_effects.csv` |
| 인기순의 검증·테스트 정확도와 Arts–Patio 차이 | `popularity.csv`, `popularity_histogram.csv`, `popularity_contrast.csv` |
| 질의 응답 시간 | `ef160_comparison.csv`, `timing_robustness.csv`, `balanced_latency.csv` |

`report/`가 이 집계를 읽어 표·도표와 PDF 본문을 구성한다. 목록 일치율은 Exact 추천 10개 중 HNSW로도 찾은 비율이다. 추천 Recall@10은 사용자별 미래 리뷰 상품 중 추천 10개에 포함된 비율의 평균이다. 상품군별 회수율은 Exact가 그 상품군에서 뽑은 추천 자리만을 분모로 삼는다. `data/`에서 비율은 대개 0~1 값이며, `popularity_contrast.csv`의 차이와 구간 단위는 %p다.

## 원자료에서 실험하기

실험 입력은 McAuley Lab의 Amazon Reviews 2023이다. 네 카테고리의 다운로드 주소, 파일 크기와 SHA-256은 `실험/sources.json`에 기록했다. [데이터셋 공식 사이트](https://amazon-reviews-2023.github.io/)

[실험 실행 안내](실험/README.md)에 4개 리뷰 파일의 출처·해시, C++ 학습기 빌드, 시드 42·43·44에서 Exact·HNSW·인기순 재계산 절차가 있다. 학습 벡터, 검색 인덱스와 원 리뷰는 별도 입력이다. 검색 인덱스를 새로 만들면 라이브러리와 구축 스레드에 따라 일부 그래프 연결이 달라질 수 있고, 질의 시간은 CPU와 실행 부하에 따라 달라진다. 제출본은 원 측정에서 보존한 값을 사용한다.

후속 실험은 앞 단계에서 만든 12개 인덱스에 같은 탐색 폭(`efSearch=160`)을 쓴다. `python3 -B 실험/pipeline.py link-study --work work --results results`를 실행하면 관찰 집계와 개입 집계를 `results/link_study/`에 저장한다. 관찰에서는 Exact 순위와 유입 연결 수 구간을 맞춰 두 상품군을 비교한다. 개입에서는 같은 질의와 표적으로 돌아가 표적으로 향하는 연결을 가린 경우와 같은 출발점의 다른 연결을 같은 수만큼 가린 경우를 비교한다. `transitions.csv`의 건수는 표집한 자리 수이고, `group_summary.csv`의 회수율은 Exact 순위별 표집 비율을 원래 분포에 맞춘 값이다.

인기순 그래프의 검증·테스트 수치는 동봉한 `실험/popularity.py`로 원 분할에서 다시 계산해 대조했다. Arts와 Patio의 신뢰구간은 두 카테고리의 테스트 사용자별 Recall 도수표만으로도 다시 계산할 수 있다. 실험용 NumPy 환경에서 다음 명령을 실행한다.

```bash
python3 -B 실험/popularity.py --histogram data/popularity_histogram.csv --out 구간검산
```

`구간검산/popularity_contrast.csv`에 Arts 평균에서 Patio 평균을 뺀 값과 30,000회 사용자 복원추출로 구한 구간이 저장된다. 글꼴의 출처와 사용 조건은 `fonts/NOTICE.txt`에 있다.
