# BKMS2 · HNSW에서 희소상품 찾기

Amazon Reviews 2023의 Health, Toys, Patio, Arts에서 HNSW가 Exact 추천 목록을 얼마나 재현하는지 비교했다. 학습 리뷰어가 1–5명인 상품을 희소상품으로 정의했다. 추천 점수와 그래프 연결 기준을 순서대로 바꾸어 미래 리뷰 적중과 검색 시간을 함께 평가했다.

## 자료

| 자료 | 내용 |
| --- | --- |
| [실험 방법과 결과](docs/BKMS2_희소상품_HNSW_실험_방법과_결과.md) | 데이터 분할부터 추천 점수, 그래프 구축, 검색 경로, 시간 비교까지 |
| [영문 발표본](docs/presentations/final_notes_rounded.pptx) · [국문 발표 PDF](docs/presentations/BKMS2_희소상품_HNSW_통합발표_개정판.pdf) · [국문 PPT](docs/presentations/BKMS2_희소상품_HNSW_통합발표_개정판.pptx) | 발표 자료 |
| [처음 읽는 실험 해설 PDF](docs/BKMS2_실험진행.pdf) · [실험 지표별 요약 PDF](docs/BKMS2_실험_지표별_요약.pdf) | 기존 실험과 연결 진단 |
| [실험 코드와 실행 안내](실험/README.md) · [실측 결과 파일 찾기](data/README.md) | 재현 절차, 표와 그래프의 원자료 |

## 주요 결과

- 기존 BPR에서 전체 Exact Top 10 일치율은 약 90%였다. 네 카테고리 모두 희소상품 회수율(45.71–72.14%)이 일반상품 회수율(93.06–95.14%)보다 낮았다. [기존 BPR 집계](data/ef160_comparison.csv)
- Exact 검색을 고정하고 추천 점수를 바꾸자 미래 리뷰 적중이 12.0건에서 1,672.0건으로 늘었다. 두 값은 추천 32만 건당 세 시드 평균이다. [점수 비교](data/hnsw_exact_reference.csv)
- 새 Exact 목록을 고정하고 그래프 구축에 상품 제목·설명을 쓰자 같은 검색 시간으로 보간한 희소상품 회수율이 3.27%에서 70.68%로 올랐다. 전체 테스트 실측에서는 텍스트와 공통 리뷰어를 함께 쓴 그래프의 미래 리뷰 적중이 1,241.7건으로 가장 많았다. [시간·경로·적중 집계](data/hybrid_path_latency/README.md)

## 재현

아래 명령은 저장소 최상위에서 실행한다.

### 저장된 집계로 기존 국문 PDF 만들기

Python 3.10.12와 ReportLab 3.6.8에서 검증했다. 동봉된 집계와 글꼴로 기존 통합 실험보고서와 한 장 요약을 만들고 SHA-256을 대조한다.

~~~bash
python3 -m pip install -r requirements.txt
python3 -B build_reports.py --output-dir 결과
python3 verify_reports.py 결과
~~~

### 원 리뷰에서 기존 BPR 비교 실행하기

Linux와 C++17 컴파일러가 필요하다. 원 리뷰 33개(약 11.36 GB)를 내려받아 검증한 뒤 카테고리 선정, 시간순 분할, 세 시드 학습, Exact·HNSW·인기순 및 기존 진단을 재실행한다. 원자료가 `raw/`에 있으면 `--download`를 생략한다. 결과는 `runs/baseline-reproduction/`에 저장한다.

~~~bash
python3 -m pip install -r requirements.txt -r 실험/requirements.txt
python3 -B reproduce.py --download --raw-dir raw --run-dir runs/baseline-reproduction
~~~

단계별 명령과 실행 환경은 [실험 실행 안내](실험/README.md)에 있다. 재측정 CSV와 원 측정값의 대조 결과는 실행 폴더의 `report_data/comparison.csv`에 저장된다. 검색 시간은 하드웨어와 동시 부하에 따라 달라질 수 있다.

### 새 추천 점수와 그래프 실험

| 단계 | 코드 | 저장된 결과 |
| --- | --- | --- |
| 추천 점수 변경과 새 Exact Top 10 계산 | [Exact 평가](실험/hnsw_exact_reference.py) | [시드별 적중](data/hnsw_exact_reference_by_seed.csv) |
| 새 Exact 목록을 고정하고 그래프 비교 | [고정 기준 평가](실험/fixed_score_graph.py) · [신호별 비교](실험/build_signal_ablation.py) | [고정 기준 결과](data/fixed_score_graph/README.md) · [그래프 조건별 결과](data/build_signal_ablation/README.md) |
| 실제·셔플 텍스트 그래프의 검색 경로 추적 | [경로 추적](실험/hybrid_path_trace.py) | [발견·확장·회수](data/hybrid_path_latency/paths_by_seed.csv) |
| 같은 검색 시간에서 회수율 비교 및 전체 테스트 실측 | [시간 측정](실험/hybrid_latency.py) | [시간–회수율 그래프](data/hybrid_path_latency/latency_recovery.pdf) · [동일 시간 보간값](data/hybrid_path_latency/equal_time_interpolation.csv) · [전체 사용자 실측](data/hybrid_path_latency/selected_test.csv) |

[고정 Exact 기준 실험](runs/fixed-reference-20261207)과 [경로·시간 실험](runs/hybrid-path-latency)은 당시 GSDS에서 사용한 Slurm 스크립트와 실행 기록을 담고 있다. 재실행에는 앞 단계의 학습 산출물, 상품 메타데이터, Faiss 빌드가 필요하다. 실행 환경을 옮길 때는 스크립트의 작업 경로를 해당 서버에 맞게 바꾼다. [입력 준비와 빌드 절차](실험/README.md)
