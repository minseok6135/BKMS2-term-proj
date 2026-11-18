# RQ1 · 이후 리뷰 전체와 Top-10 추천 비교

네 카테고리를 고른 이유, Exact와 ANN의 검색 일치율, 실제 리뷰에 대한 추천 품질은 [종합 보고서 PDF](report_RQ1.pdf)와 [Markdown 원문](report_RQ1.md)에 정리했다.

카테고리별로 고유 리뷰 상품이 3개 이상인 전체 사용자를 유지한다. 사용자별 리뷰를 시간순으로 정렬한 뒤 전체 리뷰 수를 n이라고 할 때 앞에서 min(⌊4n/5⌋, n−2)개를 모두 학습에 사용한다. 나머지 리뷰 전체를 그 사용자의 미래 정답으로 삼으므로 미래 상품이 최소 2개이며 학습 이력의 상한은 없다. 동일 시각의 리뷰는 상품 ID 순으로 정렬한다. 이 분할은 사용자별 시간 순서를 기준으로 한다.

유지 사용자 전체에서 카테고리별로 검증 2,000명과 테스트 8,000명을 비복원 추출했다. 같은 모델·사용자·후보 상품에서 Exact와 ANN이 각각 추천한 10개를 사용한다. 검색 일치율은 과거 상품을 포함한 두 검색 목록의 교집합으로 계산한다. 추천 품질은 과거 상품을 전부 제외하고 적중 수를 H, 사용자별 미래 정답 수를 N이라고 할 때 Precision@10 = H/10, Recall@10 = H/N으로 집계한다. 세 시드(42·43·44)를 평균하고 추천은 HNSW M=32, efSearch=160으로 고정한다. [추천 품질](results/report_ko.md) · [카테고리별 수치](all_history_results/summary.csv) · [평가 표본 분포](all_history_results/splits.csv) · [검색 일치율](all_history_results/search_overlap.csv)

저장소 루트에서 아래 명령으로 재현한다. Python 3.12와 g++를 사용하며, 새 실행의 결과는 기본적으로 `work/rq1-all-history-reproduction/results/`에 저장한다.

```bash
python3 -m venv work/rq1-tutorial-venv
work/rq1-tutorial-venv/bin/python -m pip install -r rq1/requirements-tutorial.txt
bash rq1/run.sh
```

보존된 추천 목록을 다시 집계하려면 `OPENBLAS_NUM_THREADS=1 work/rq1-tutorial-venv/bin/python rq1/future_summary.py`를 실행한다.

## 이전 사용자당 과거 5개 고정 실험

고유 리뷰 상품이 7개 이상인 사용자 중에서 표본을 뽑고 첫 5개 이후의 리뷰 전체를 정답으로 삼았다. 이 실험은 `RQ1_HISTORY_POLICY=five bash rq1/run.sh`로 재현한다. [5개 고정 결과](future_results/report_ko.md) · [시드별 적중 수](future_results/by_seed.csv)

## 이전 단일 정답 Adam 실험

이전 단일 정답 실험은 네 카테고리의 기존 데이터 분할에서 튜토리얼의 BPR-Adam, Exact 내적 검색과 HNSW를 사용한다. 카테고리당 학습 이력이 5개인 검증 사용자 2,000명, 테스트 사용자 8,000명과 학습 시드 42·43·44를 유지한다. 각 카테고리의 전체 학습 상호작용으로 모델을 학습한다. [실험 보고서](tutorial_results/report_ko.md) · [설정별 측정값](tutorial_results/metrics.csv)

- 튜토리얼 3절에 따라 64차원 BPR과 상품 편향을 Adam으로 학습한다. 학습률은 0.01, 배치는 1,024, L2 계수는 0.05, 학습 기간은 50 epochs다. 기존 최적화 비교에서 검증한 Adam 벡터를 재사용한다. 구현과 PyTorch 수치 검증 기록은 아래 학습 방식 비교에 있다.
- 5-2절의 ANN Recall@10은 과거 상품을 포함한 Exact와 HNSW의 상위 10개 상품으로 잰다. 인덱스는 M=32, FAISS 기본 efConstruction=40, efSearch는 10·20·40·80·160이며, 구축과 검색은 인덱스당 한 스레드에서 수행한다.
- 5-3절의 추천 품질은 전체 학습 사용자 중 가장 긴 이력만큼 추가 검색한 뒤 이미 본 상품을 제외하고 마지막 리뷰의 적중률(HR@10)과 순위 점수(NDCG@10)로 평가한다. 비교 기준은 인기순과 Exact이며, 노트북에서 제시한 HNSW ef=10·160과 프로젝트의 검증 일치율 95% 조건을 보고한다. 동일 정확도 비교는 검증에서 160까지 미달이면 efSearch를 추가로 높여 선택한 뒤 별도 테스트 사용자에서 추천 품질을 측정한다. 프로젝트의 시간 측정 제외 방침을 따른다.

원본 노트북에 기록된 NumPy 2.1.3과 FAISS 1.15.1을 사용한다. 저장소 루트에서 다음과 같이 실행한다.

```bash
python3 -m venv work/rq1-tutorial-venv
work/rq1-tutorial-venv/bin/python -m pip install -r rq1/requirements-tutorial.txt
bash rq1/run_single_target.sh
```

분할과 Adam 가중치가 없으면 생성하고, 측정 결과를 `work/rq1-tutorial-reproduction/results/`에 기록한다. 보관된 실측 목록에서 표를 다시 만들려면 `OPENBLAS_NUM_THREADS=1 work/rq1-tutorial-venv/bin/python rq1/tutorial_summary.py`를 실행한다.

## 이전 단일 샘플 SGD 비교

Amazon Reviews 2023의 네 카테고리에서 같은 BPR 모델의 검색 방식을 바꿨을 때 상위 10개 목록의 일치율과 추천 품질이 어떻게 달라지는지 비교한다. 결과는 [단일 샘플 SGD 보고서](results/online_sgd_report_ko.md), [카테고리 요약](results/category_summary.csv), [전체 설정별 측정값](results/metrics.csv), [검증에서 선택한 설정](results/selected_settings.csv), [검증 기록](results/verification.json)에 있다.

### 실험 조건

- 전수 집계에서 선정한 네 카테고리를 각각 독립적으로 처리한다. 공식 0-core rating-only 파일의 SHA-256을 기존 manifest와 대조한다. 사용자–아이템별 최소 timestamp를 남기고 사용자의 고유 상품이 3개 이상이면 유지한다. timestamp와 상품 ID 순으로 마지막은 테스트, 직전은 검증, 앞부분은 학습이다. 학습에서 한 번 이상 등장한 상품 전체가 검색 대상이다.
- 카테고리마다 학습 이력이 정확히 5개인 사용자를 ID 사전순으로 정렬한 뒤 동일한 난수 시드 20261118로 비복원 추출한다. 앞 2,000명은 검증, 다음 8,000명은 테스트에 배정한다. 검증과 테스트 사용자는 모두 전체 모델 학습에 자신의 과거 학습 기록을 제공한다. 각 카테고리의 모든 모델·검색 설정은 같은 평가 목록을 사용한다.
- 시드 42, 43, 44로 각각 64차원 BPR을 학습한다. 학습 목표는 양성 상품의 점수가 미관측 음성 상품보다 높아지도록 하는 쌍별 로그 손실과 L2 벌점이다. 사용자·상품 벡터는 표준편차 0.1의 정규분포, 상품 편향은 0으로 초기화한다. 매 epoch 학습 쌍 전체를 섞고 각 양성당 사용자 학습 이력에 없는 상품 하나를 전체 학습 카탈로그에서 균일 추출한다. 학습률 0.05, 제곱합에 곱하는 L2 계수 0.05, 50 epochs를 공통 적용한다. CPU C++ 구현은 단일 샘플 SGD를 사용하며, 제공된 튜토리얼은 미니배치 Adam을 사용한다.
- 상품 벡터 끝에 학습한 상품 편향, 사용자 벡터 끝에 1을 붙인다. 두 검색 방식 모두 같은 65차원 float32 내적 점수를 사용한다. 검증 쿼리에서는 학습 상품 5개를 제외하고, 테스트 쿼리에서는 학습 상품과 검증 상품을 제외한다. 검증 상품이 카탈로그 밖이면 제외할 후보가 하나 줄어든다. 각 방법은 검증에서 15개, 테스트에서 16개를 먼저 검색한 뒤 정렬 순서를 유지해 최종 10개를 고른다.
- Exact 기준은 FAISS IndexFlatIP이다. HNSW는 IndexHNSWFlat, 내적 거리 설정, efConstruction 40, M 16·32, efSearch 16·32·64·128·256을 사용한다. 대표 고정 조건은 M 32, efSearch 64이다. 정확도 목표 비교에서는 모델 시드와 M마다 검증 ANNRecall@10이 0.95 이상인 가장 작은 efSearch를 고정한 후 테스트한다. 전 범위에서 미달이면 선택한 값은 공란이다.
- ANNRecall@10은 필터링한 두 목록의 교집합 크기를 10으로 나눈 값이다. 추천 Recall@10은 보류한 정답 1개를 찾은 사용자의 비율이고, NDCG@10은 찾은 순위에 로그 할인을 적용한다. 품질 차이의 부호는 HNSW − Exact이다. 학습 카탈로그 밖 정답은 전체 표본에서 두 방법 모두 0점이다. 별도 warm 열은 학습 카탈로그에 정답이 있는 사용자를 대상으로 계산한다.
- 세 시드의 동일 가중 평균을 사용한다. 요약 CSV의 seed_sd는 시드별 평균의 표본 표준편차이다. ci_low·ci_high는 평가 사용자를 단위로 세 시드와 두 검색 방식의 결과를 묶어 2,000번 재추출한 품질 차이의 95% 백분위 구간이다. 고정된 학습 모델과 평가 이력 조건에서의 사용자 표본 변동을 나타낸다. 일부 시드만 검증 목표를 달성한 경우에는 선택 결과를 시드별로 공개하고, 세 시드 평균 칸은 비워 둔다.

### 재현

저장소 루트에서 Python 3.12, g++ 및 아래 패키지를 사용한다.

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r rq1/requirements.txt
bash rq1/run_online_sgd.sh
```

재실행하면 새 모델·인덱스·보고서를 work/rq1-reproduction/에 생성한다. RQ1_WORK와 RQ1_RESULTS 환경변수로 재실행의 중간 산출물과 결과 경로를 지정할 수 있다. 원본은 raw/에 저장된다. 정수 ID로 변환한 학습 기록과 평가 목록, 학습 로그, 모델 벡터, HNSW 인덱스, 실제 추천 ID는 최초 실측 기준 work/rq1/ 아래에 보존했다. 쿼리 원본 ID를 복원할 때는 카테고리별 유지 사용자와 학습 상품에 각각 사전순으로 0부터 정수 ID를 부여한다. 계산을 병렬화한 최초 실행에서도 각 모델의 학습은 단일 스레드, 각 FAISS 인덱스의 구축·평가는 4스레드로 수행했다. FAISS 멀티스레드 그래프 구축은 스케줄링에 따라 링크가 달라질 수 있으므로 실측 인덱스와 벡터의 SHA-256을 검증 기록에 담았다.

기존 실측 추천 ID, 인덱스, 모델로 결과를 다시 검산하려면 저장소 루트에서 다음을 실행한다.

```bash
OPENBLAS_NUM_THREADS=1 .venv/bin/python rq1/summarize.py
```

검산은 모든 최종 추천 ID의 범위·중복·과거 상품 제외·정답 순위·교집합을 확인하고, 검증 자료로 선택된 설정과 시드별 검색 결과를 대조한다. 각 모델에서 검증·테스트 각각 16개 쿼리는 별도의 직접 내적 계산으로 Exact 상위 10개 점수와 대조한다.

## Adam과 SGD 학습 방식 비교

같은 학습 분할과 평가 사용자에서 튜토리얼 방식 Adam, 기존 단일 샘플 SGD, Adam과 배치 크기·학습률을 맞춘 SGD 및 인기순을 비교했다. 모든 방식의 상위 10개는 Exact로 구했다. [학습 방식 비교 결과](optimizer/results/report_ko.md)와 [시드별 측정값](optimizer/results/by_seed.csv)에 원래 RQ1 측정과 별도로 기록했다.

튜토리얼의 Adam은 학습률 0.01, 배치 1,024, β₁=0.9, β₂=0.999, ε=10⁻⁸이다. CPU 구현은 이번 배치에 등장한 행의 기울기를 중복을 포함해 합산한다. 행이 다음에 사용될 때 그동안 기울기가 0이었던 배치들의 모멘텀 변화와 가중치 이동을 반영한다. 최종 가중치를 저장할 때 모든 행을 마지막 배치까지 갱신한다. 계산량을 줄인 이 수치 구현은 PyTorch CPU dense Adam과 고정된 입력으로 대조했다. 동일한 50 epochs, 처음 가중치, 미니배치와 음성 표본을 사용한 대조 오차와 긴 미사용 구간에 대한 검증은 [검증 파일](optimizer/results/optimizer_verification.json)에 있다.

저장소 루트에서 아래 명령으로 재현할 수 있다. 설치된 PyTorch는 수치 검증에 사용한다. 전체 재실행은 work/rq1-optimizer-reproduction/ 아래에 별도 저장한다.

```bash
.venv/bin/python -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.11.0
bash rq1/optimizer/run.sh
```

현재 작업공간에 보존된 사용자별 추천 목록으로 요약을 다시 만들려면 `.venv/bin/python rq1/optimizer/compare.py summarize`를 실행한다.

### 조정한 SGD 모델의 ANN Recall과 추천 Recall

학습률 0.01·배치 1,024로 학습한 SGD 모델의 벡터를 그대로 사용해 네 카테고리의 Exact와 HNSW를 비교했다. 대표 조건은 M=32, efSearch=64다. [카테고리별 결과와 전체 평균](optimizer/results/batch_sgd_ann/report_ko.md) 및 [시드·검색 설정별 결과](optimizer/results/batch_sgd_ann/metrics.csv)에 측정값을 기록했다.

다음 명령은 저장된 조정 SGD 모델에서 HNSW를 다시 구축하고 검증·테스트한다. 원래 RQ1의 전체 검색 설정을 쓰며 기존 최적화 비교에서 보관한 조정 SGD의 Exact 추천 순위와 전 사용자에 대해 대조한다. RQ1_OPT_WORK로 동결된 모델 디렉터리를 지정할 수 있다.

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4 \
RQ1_BATCH_ANN_WORK="$PWD/work/rq1-batch-sgd-ann-reproduction" \
RQ1_BATCH_ANN_RESULTS="$PWD/work/rq1-batch-sgd-ann-reproduction/results" \
.venv/bin/python rq1/optimizer/batch_sgd_ann.py run
```

최초 실측의 인덱스와 추천 목록을 사용해 재집계하려면 `.venv/bin/python rq1/optimizer/batch_sgd_ann.py summarize`를 실행한다.
