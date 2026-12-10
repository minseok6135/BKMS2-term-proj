# BKMS2 · 상품 희소성과 추천 성능 재현

Amazon Reviews 2023의 Health, Toys, Patio, Arts에서 상품 희소도에 따른 Exact·HNSW·인기순 추천의 정확도와 검색 시간을 비교했다. 모든 명령은 이 README가 있는 저장소 최상위에서 실행한다.

## 후속 실험과 발표 자료

[실험 방법과 결과](BKMS2_희소상품_HNSW_실험_방법과_결과.md)에 기존 PDF의 결과부터 그래프 연결 기준을 바꾼 실험까지 정리했다. 발표 자료는 [영문 최종 발표본과 발표자 노트](final_notes_rounded.pptx), [국문 발표본](BKMS2_희소상품_HNSW_통합발표_개정판.pptx), [국문 PDF](BKMS2_희소상품_HNSW_통합발표_개정판.pdf)에서 볼 수 있다.

| 실험 | 실행 코드 | 결과와 측정 조건 |
| --- | --- | --- |
| 새 추천 점수의 Exact 목록을 고정하고 HNSW 그래프 비교 | [그래프 비교](실험/fixed_score_graph.py) | [상품군별 회수율과 미래 리뷰 적중](data/fixed_score_graph/README.md) |
| 그래프 구축 시 공통 리뷰어와 제목·설명의 기여도 비교 | [네 조건 비교](실험/build_signal_ablation.py) | [조건별 결과와 기여도](data/build_signal_ablation/README.md) |
| 실제 설명과 뒤섞은 설명으로 만든 그래프에서 검색 경로 추적 | [경로 추적](실험/hybrid_path_trace.py) | [발견·탐색·회수 건수](data/hybrid_path_latency/paths_by_seed.csv) |
| 같은 검색 시간에서 회수율 비교 | [시간 측정](실험/hybrid_latency.py) | [측정 조건과 결과](data/hybrid_path_latency/README.md) · [시간별 회수율 그래프](data/hybrid_path_latency/latency_recovery.pdf) |

실제 GSDS 작업에 사용한 Slurm 스크립트에는 당시의 작업 디렉터리와 환경 경로가 들어 있다. [그래프 비교와 입력 준비](runs/fixed-reference-20261207) · [검색 경로와 시간 측정](runs/hybrid-path-latency)

[HNSW 추가 실험 요약 (PDF, 6쪽)](BKMS2_실험_지표별_요약.pdf)은 그래프를 만들 때 희소상품이 이웃 후보에 얼마나 자주 오르는지, 연결을 늘리거나 복원하면 Exact 상위 10개를 더 잘 찾는지 정리한다. [실험별 코드와 결과](실험/README.md#후속-hnsw-실험별-코드와-결과)

**별도 실험 · 추천 기준 변경.** 리뷰 이력과 상품 텍스트를 점수에 반영하자 회당 평균 실제 리뷰 적중이 Exact는 12건에서 1,672건, HNSW는 13건에서 1,178건으로 늘었다. 같은 32,000명에게 10개씩 추천한 결과다. [희소·일반상품별 변경 전후 비교](실험/README.md#추천-기준을-바꾼-별도-실험)

중간발표 이후 진행한 기존 실험과 후속 검증 설계는 [실험 진행 보고서 (PDF, 16쪽)](BKMS2_실험진행.pdf)에 있다.

## 국문 PDF 만들기

제출 당시의 실측 집계와 한글 글꼴을 포함했다. PDF 생성과 검증에 사용한 환경은 Linux, Python 3.10.12, ReportLab 3.6.8이다.

```bash
python3 -m pip install -r requirements.txt
python3 -B build_reports.py --output-dir 결과
python3 verify_reports.py 결과
```

`결과/`에 통합 보고서와 A4 한 장 요약을 저장한다. 마지막 명령은 각 PDF가 제출본과 바이트 단위로 같은지 SHA-256으로 확인한다. 원고나 수치를 고쳐 새 판을 만들면 해시도 달라진다.

## 원 리뷰에서 모든 실험 재실행

Linux와 C++17 컴파일러(`g++`)를 사용한다. 아래 명령은 공식 압축 리뷰 33개(약 11.36 GB)를 내려받고 SHA-256을 검증한 뒤, 카테고리 선정부터 보고서 검산까지 실행한다. 원자료가 `raw/`에 이미 있으면 마지막 명령에서 `--download`를 생략한다. 모델 재학습과 그래프 구축에는 별도의 메모리와 디스크 공간이 필요하며, 네 카테고리 동시 시간 측정에는 물리 코어 네 개를 사용한다. [실험 환경과 단계별 명령](실험/README.md)

```bash
python3 -m pip install -r requirements.txt -r 실험/requirements.txt
python3 -B reproduce.py --download --raw-dir raw --run-dir runs
```

1. 33개 카테고리의 선정 통계를 계산하고, 선정된 네 카테고리에서 학습·검증·테스트 분할을 만든다.
2. BPR을 세 시드로 학습해 Exact·HNSW·인기순을 평가한다. 탐색 폭별 일치율, 실제 미래 리뷰 적중, 질의 시간, 리뷰어 수별 회수율, 유입 연결 차단과 방문 추적을 측정한다.
3. 보고서에 인용한 예비 Exact 실험과 사용자 이력 길이 비교를 다시 수행한다. 주실험의 Exact 적중 수·정밀도·Recall은 원 기록과 대조한다.
4. 이번 실행에서 계산한 CSV를 `runs/report_data/`에 모아 `runs/재실행_실험결과.pdf`를 만든다. `runs/report_data/comparison.csv`에서 원 측정과 달라진 값 및 재측정 시간을 확인한다. `runs/submitted_pdf/`에는 제출 당시의 실측값으로 조판하고 해시를 확인한 통합 보고서와 한 장 요약이 저장된다. 검색 시간은 CPU와 부하에 따라 달라질 수 있다.

중단 후 앞 단계 결과를 재사용하려면 `--from-stage`를 지정한다. 예를 들어 사용자 이력 비교까지 끝난 실행은 `python3 -B reproduce.py --run-dir runs --from-stage aggregate`로 마무리할 수 있다. PDF 생성용 Python을 따로 설치한 경우 `--pdf-python /path/to/python`으로 지정한다.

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

## 개별 실험을 다시 계산하기

실험 입력은 McAuley Lab의 Amazon Reviews 2023이다. 네 카테고리의 다운로드 주소, 파일 크기와 SHA-256은 `실험/sources.json`에 기록했다. [데이터셋 공식 사이트](https://amazon-reviews-2023.github.io/)

[실험 실행 안내](실험/README.md)에 4개 리뷰 파일의 출처·해시, C++ 학습기 빌드, 시드 42·43·44에서 Exact·HNSW·인기순 재계산 절차가 있다. 학습 벡터와 검색 인덱스는 원 리뷰에서 생성한다. 검색 인덱스를 새로 만들면 라이브러리와 구축 스레드에 따라 일부 그래프 연결이 달라질 수 있고, 질의 시간은 CPU와 실행 부하에 따라 달라진다. 제출본은 원 측정에서 보존한 값을 사용한다.

후속 실험은 앞 단계에서 만든 12개 인덱스에 같은 탐색 폭(`efSearch=160`)을 쓴다. `python3 -B 실험/pipeline.py link-study --work work --results results`를 실행하면 관찰 집계와 개입 집계를 `results/link_study/`에 저장한다. 관찰에서는 Exact 순위와 유입 연결 수 구간을 맞춰 두 상품군을 비교한다. 개입에서는 같은 질의와 표적으로 돌아가 표적으로 향하는 연결을 가린 경우와 같은 출발점의 다른 연결을 같은 수만큼 가린 경우를 비교한다. `transitions.csv`의 건수는 표집한 자리 수이고, `group_summary.csv`의 회수율은 Exact 순위별 표집 비율을 원래 분포에 맞춘 값이다.

인기순 그래프의 검증·테스트 수치는 동봉한 `실험/popularity.py`로 원 분할에서 다시 계산해 대조했다. Arts와 Patio의 신뢰구간은 두 카테고리의 테스트 사용자별 Recall 도수표만으로도 다시 계산할 수 있다. 실험용 NumPy 환경에서 다음 명령을 실행한다.

```bash
python3 -B 실험/popularity.py --histogram data/popularity_histogram.csv --out 구간검산
```

`구간검산/popularity_contrast.csv`에 Arts 평균에서 Patio 평균을 뺀 값과 30,000회 사용자 복원추출로 구한 구간이 저장된다. 글꼴의 출처와 사용 조건은 `fonts/NOTICE.txt`에 있다.
