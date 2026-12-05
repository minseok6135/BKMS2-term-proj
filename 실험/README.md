# 원자료에서 실험 결과 재현하기

네 Amazon Reviews 2023 카테고리(Health, Toys, Patio, Arts)의 리뷰로 학습·검증·테스트 분할부터 BPR, Exact, HNSW, 인기순 및 후속 진단까지 계산하는 코드다. 원 측정 집계는 `../data/`에 있고 PDF 생성 명령은 `../README.md`에 있다. 아래 명령에서 `RAW`는 압축 리뷰, `WORK`는 분할·모델, `RESULT`는 실험 출력 디렉터리다. 개별 명령은 저장소의 `실험/`에서 실행한다. 전체 절차를 한 번에 실행하려면 저장소 최상위의 `reproduce.py`를 사용한다. 실행 중 생성한 임베딩과 사용자별 결과는 작업 폴더에 저장된다.

## 선정 통계와 예비 실험

`historical_sources.json`은 선정 통계에 사용한 33개 원본의 공식 주소, 크기, SHA-256을 담고 있다. 모든 카테고리에서 사용자·상품 쌍의 첫 리뷰를 남기고 사용자마다 최근 두 상품을 보류해 학습 카탈로그 크기, 희소상품 비율, 평균 이력을 계산한다. 예비 실험은 본 실험과 별도 분할을 만든다. 평가 대상으로 뽑힌 사용자의 앞선 이력을 다섯 개로 고정한 뒤 세 시드의 Exact Recall@10을 평균한다. `reconcile`은 주실험의 새 Exact 목록을 테스트 사용자별 미래 리뷰와 대조해 적중 수·정밀도·Recall을 계산하고, 과거 실행에 기록된 세 값과 나란히 저장한다.

```bash
python fetch_sources.py --raw-dir "$RAW"
python historical.py census --raw-dir "$RAW" --work "$WORK" --out "$RESULT/historical"
python historical.py pilot --raw-dir "$RAW" --work "$WORK" --out "$RESULT/historical"
# 주실험의 exact 단계가 완료된 뒤 실행한다.
python historical.py reconcile --work "$WORK" --out "$RESULT/historical"
```

## 입력과 환경

- `sources.json`에는 McAuley Lab의 공식 `benchmark/0core/rating_only` 압축 CSV 주소, 바이트 수, SHA-256, 원래 센서스의 기준 수가 들어 있다. 네 파일을 이름을 유지한 채 한 디렉터리에 둔다. 합계는 1,609,315,519바이트다. 입력에서 사용하는 필드는 `user_id`, `parent_asin`, `timestamp`다. 별점 임계값은 두지 않는다.
- 센서스는 마지막 두 상품을 보류한 선정용 분할이다. `sources.json`의 `train_interactions`는 원자료 식별용 센서스 수다. 본 실험의 실제 학습 건수는 새로 생성하는 `split.json`에서 확인한다.
- 참조 환경은 Linux x86-64, Python 3.12.3, NumPy 2.1.3, DuckDB 1.4.3, faiss-cpu 1.15.1, C++17 `g++`다. `requirements.txt`에 과학계산 라이브러리 버전을 고정했다. 단일 CPU 고정 측정에는 Linux affinity API가 필요하다. BLAS와 Faiss 검색은 한 스레드로 실행한다. 분할 SQL은 6스레드, 메모리 한도 20GB다. 학습 중에는 수백만 사용자와 64차원 Adam 파라미터·모멘트를 메모리에 유지한다. 충분한 RAM, DuckDB 임시 공간 및 별도 출력 저장공간을 준비한다.

```bash
python -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
RAW=/path/to/reviews
WORK=/path/to/new/work
RESULT=/path/to/new/results
python pipeline.py all --original-timing --raw-dir "$RAW" --work "$WORK" --results "$RESULT"
```

`all`은 아래 단계를 차례로 실행하며 마지막에 그래프 연결 후속 실험을 수행한다. 인기순의 검증·테스트 표와 별도 시간 측정, 3.4절의 사용자 이력 재학습 및 최종 보고서 집계는 아래에 별도로 적었다. 같은 원본 모델이 있는 경우 `prepare`와 `train`을 건너뛰고 해당 단계부터 시작할 수 있다. 기존 연구 자료에 새 측정 파일을 덮어쓰지 않으려면 결과 경로를 새로 지정한다.

| `pipeline.py` 단계 | 입력 → 결과 | 내용 |
|---|---|---|
| `compile` | `native/train.cpp`, `native/adam.hpp` → `WORK/bin/train` | 원 BPR 미니배치 Adam 구현을 C++17로 빌드한다. |
| `prepare` | `RAW/<category>.csv.gz` → `WORK/<category>/` | 사용자·상품 중복에서 첫 리뷰를 취하고, 고유 상품 3개 이상인 사용자를 시간·상품 ID순으로 정렬한다. 처음 `min(floor(0.8n), n−2)`개가 학습용이고 나머지는 미래 정답이다. 난수 시드 20261118로 검증 2,000명과 별도 테스트 8,000명을 뽑는다. |
| `train` | `users.i32`, `items.i32`, `offsets.i32` → `<category>/<seed>/adam/` | 시드 42, 43, 44마다 64차원 BPR, 배치 1,024, 학습률 0.01, L2 계수 0.05로 50에포크 학습한다. 사용자 행은 64차원, 상품 행은 편향을 포함해 65차원이다. |
| `exact` | `cohort.npz`, `adam/` → `<seed>/rankings.npz`, `evaluation.json` | 원 실험과 같은 Faiss `IndexFlatIP`, 2,000개씩 점수 계산, 과거 상품 제외 후 상위 10개. 모델 및 분할 체크섬을 기록한다. |
| `search` | 모델·Exact 목록 → `RESULT/search/<category>/<seed>/` | HNSW(`M=32`, `efConstruction=40`, 정해진 상품 순서로 단일 스레드 삽입) 구축. 공통 폭 10, 20, 40, 80, 160, 320, 480에서 탐색한다. `raw_overlap.csv`는 본 상품 포함, `sweep.csv`는 본 상품 제외와 실제 미래 적중이다. `test_rankings.npz`, `test_timings_ns.npz`, `test.csv`는 전체 사용자 시간 실험의 출력이다. 보고서 주 비교에는 네 카테고리 공통 폭 160을 쓴다. |
| `rank` | `WORK` 모델·Exact, `search/.../legacy.npz` → `RESULT/ranking/<category>/<seed>/` | 테스트 미래 상품의 전체 카탈로그 BPR·인기순 순위, 인기순 top 10, 공동 미적중 진단, 사용자별 지표를 계산한다. 동점은 내부 상품 ID순이다. |
| `degree` | 네 카테고리의 `WORK`, `RESULT/search` → `RESULT/analysis/reviewer_degree_*.csv` | Exact 추천 자리를 학습 리뷰어 수별로 나누어 회수율을 구한다. 경계값 1·3·5·10, Exact 순위 1–10 동일 가중치, 같은 사용자의 시드를 묶은 군집 표준오차를 계산한다. 저장된 95% 구간은 보정 전 회수율 차이에 해당한다. |
| `graph` | `hnsw.faiss`, 학습 상품 ID, Exact·HNSW 목록 → `RESULT/analysis/hnsw_indegree.csv` | 0층에서 자기 연결과 중복을 제외한 서로 다른 유입 이웃을 센다. 추천 자리에 따른 가중 평균과 카탈로그 상품별 균등 평균을 구분한다. |
| `cutoff` | 모델, `search`, `ranking` → `RESULT/analysis/hnsw_only_cases.csv` | ef=160에서 HNSW만 적중한 정답의 Exact 순위·10위 경계 점수와 누락 순위를 확인하고 같은 사용자에게 공통 폭 480을 재적용한다. |
| `timing` | 모델·그래프·인기순 기준 목록 → `RESULT/balanced_latency/` | 카테고리마다 같은 테스트 사용자 288명에게 일곱 폭, Exact, 인기순을 모두 실행한다. 검증 사용자 200명 예열 뒤 각 시드에서 3회 측정한다. 매 반복에 각 방법의 실행 위치와 바로 앞 방법을 균등 배정한다. |
| `link-study` | 모델·그래프·테스트 목록 → `RESULT/link_study/{observation,intervention}/` | 같은 12개 인덱스에서 유입 연결 수를 맞춘 관찰 비교와, 표적 연결·대조 연결을 각각 가린 실험을 수행한다. 폭은 160으로 고정한다. |

`prepare`에는 `--category`를, `train`, `exact`, `search`, `rank`에는 `--category`와 `--seed`를 선택적으로 줄 수 있다. 예를 들어 `python pipeline.py search --work "$WORK" --results "$RESULT" --category Toys_and_Games --seed 42`는 해당 모델만 검색한다. 명령별 옵션은 `python pipeline.py --help`로 확인한다.

`train`은 `adam/fit.json`에 사용자·상품 가중치와 학습 로그(`training.csv`)의 SHA-256을 저장한다. 중단 후 `train`이나 `exact`를 실행하면 이 해시를 확인한다. 출력 해시가 없는 이전 `fit.json`은 같은 카테고리·시드·분할의 `evaluation.json`에서 가중치를 확인할 수 있을 때 재사용한다. 두 기록 모두 가중치를 확인해 주지 못하면 별도 `WORK`에 분할을 준비하고 다시 학습한다. 원 연구에서 `fit.json` 없이 보관한 모델은 `exact`부터 실행할 수 있으며, 최초 평가 시 가중치 해시가 기록된다.

## 그래프 연결 후속 실험

`search`까지 완료된 네 카테고리와 세 시드가 있으면 아래 명령으로 후속 실험만 다시 실행할 수 있다. 관찰 분석은 테스트 사용자 8,000명의 Exact 상위 10자리 전부를 사용한다. 개입 실험은 각 그래프에서 상품군·순위별로 최대 40자리를 뽑아 같은 자리의 원래 그래프, 대조 연결 차단, 표적 연결 차단을 비교한다.

```bash
python pipeline.py link-study --work "$WORK" --results "$RESULT"
```

`link_study/observational.py`는 순위·연결 수 구간별 분모와 회수 건수, 표준화 전후 차이를 계산한다. `RESULT/analysis/hnsw_indegree.csv`가 있으면 같은 그래프에서 집계한 연결 수와 회수 건수를 대조한다. `link_study/intervention.py`는 표본 시드 20261206, 연결 시드 20261207을 사용한다. 표적 유입 연결의 절반을 추첨한 뒤 같은 출발 상품에서 내적 점수가 가장 가까운 대조 연결을 고른다. 점수 차이가 그 출발 상품의 이웃 점수 범위의 10% 이내인 쌍만 두 조건에서 차단한다. 각 질의에서 `trace_visits.py`가 탐색 중 표적의 점수를 계산했는지 확인하며, 원본·두 차단 조건 모두에서 추적 전후의 추천 목록과 점수를 대조한다.

이미 전체 자리 자료가 있으면 아래 명령으로 평균과 95% 구간만 다시 구할 수 있다. `link_study_slots/`는 사용자·상품 ID를 포함한 중간자료다. PDF가 읽는 집계에는 이 ID가 없다.

```bash
python link_study/reduce_intervention.py --input "$RESULT/link_study_slots" \
  --out "$RESULT/link_study/intervention" --replicates 2000
```

## 인기순 및 사용자 이력 비교

```bash
python popularity.py --work "$WORK" --out "$RESULT"
python time_popularity.py --work "$WORK" --ranks "$RESULT/ranking" --out "$RESULT/popularity_time.csv"
for category in Health_and_Household Toys_and_Games Patio_Lawn_and_Garden Arts_Crafts_and_Sewing; do
  python history.py prepare --work "$WORK" --raw "$RAW" --category "$category" --out "$RESULT/history"
  for seed in 42 43 44; do
    python history.py fit --category "$category" --seed "$seed" --trainer "$WORK/bin/train" --out "$RESULT/history"
  done
done
python history.py summarize --out "$RESULT/history"
```

인기순은 학습에서 상품을 리뷰한 서로 다른 사용자 수를 내림차순으로 정렬한다. 같은 사용자·상품 쌍은 이미 한 번만 들어 있다. 예측에는 카테고리당 결정적 순위 하나를 쓰고, 사용자가 본 상품을 제외한다. 인기순의 반복 질의는 시간 측정 횟수다. 세 개의 별도 인기순 모델로 집계하지 않는다. 이력 비교는 추가 학습으로, 같은 적격 사용자와 미래 정답을 두고 첫 5개와 전체 과거 상품으로 개인 벡터를 추정한다. 네이티브 훈련기의 직접 실행 인수는 `train SPLIT_DIR OUTPUT_DIR SEED adam 50`이다.

이력 비교를 재개할 때 `fit`은 준비된 학습 입력 세 파일과 평가 이력·정답을 SHA-256으로 확인한다. 이미 완료한 시드는 카테고리·시드·훈련기 해시와 사용자별 결과의 해시까지 일치해야 재사용한다. 변경된 훈련기로 재실험할 때는 새 이력 결과 경로를 쓴다. 학습 입력 해시가 없는 이전 형식은 같은 원본으로 `history.py prepare`를 한 번 실행하면 된다. 원 분할에서 기대되는 세 입력을 독립적으로 복원해 대조한 뒤 기존 학습 결과를 이어 쓸 수 있도록 해시를 저장한다.

## 보고서용 집계

```bash
python report_results.py --work "$WORK" --results "$RESULT" --complete --out "$RESULT/report_data" --reference ../data
```

비어 있는 출력 폴더를 지정한다. `--complete`는 33개 선정 통계, 예비 실험, 인기순·사용자 이력, HNSW 연결 실험을 포함해 보고서 입력 전체를 수집한다. 각 표와 원 집계의 비교 결과는 `comparison.csv`에 기록된다. 한 카테고리나 일부 단계를 검산하는 명령은 [집계별 검산 방법](집계.md)에 있다.

## 기록과 재현 범위

- `WORK`에는 분할과 모델을, `RESULT`에는 재계산한 결과를 둔다. `cohort.npz`는 검증 후 테스트 순서의 사용자, 과거 상품, 미래 상품과 경계를 담는다. 음수 미래 상품 ID는 학습 카탈로그 밖 상품이다. 해당 상품도 미래 Recall 분모에 포함한다. 사용자별 목록과 시간 배열은 실행자가 보관할 중간자료다.
- `legacy.npz`의 추천 목록은 원 진행보고서처럼 카테고리 최장 이력 수만큼 후보를 더 검색해 걸러낸다. `sweep.csv`와 질의 시간 실험은 사용자별로 `min(카탈로그 크기, 10+해당 이력 수)`를 검색해 과거 상품을 제외한다. Raw 목록은 필터 없이 10개를 사용한다. 검색 top-10 일치율과 미래 리뷰 상품의 사용자 평균 Recall@10은 분모가 다르다.
- `--original-timing`은 원 서버의 전체 표본 측정처럼 HNSW 인덱스 구축을 마친 후 카테고리별 작업 네 개를 동시에 실행한다. 작업당 코어 하나를 사용하며 시드는 42, 43, 44 순이다. 각 테스트 사용자에서 Exact, 공통 폭 160, 당시 함께 측정했던 보조 HNSW 호출(Health 320, 나머지 480)을 같은 순서 규칙으로 실행한다. 보고서에는 공통 폭 160을 비교한다. 단일 카테고리 진단용 `pipeline.py search`는 기본적으로 Exact와 160을 측정한다. `timing`은 별도 288명 순서균형 설계를 재사용한다. 기기·CPU 부하·캐시·컴파일러·Faiss 빌드에 따라 지연시간이나 근접 동점 순위가 달라질 수 있다. 타이머는 준비된 사용자 벡터의 단일 검색과 필터링을 측정하고 학습·인덱스 구축은 포함하지 않는다.
- 분할 SQL은 `future.py`의 전체 이력 경로, Exact는 같은 코드의 Flat 검색, BPR은 `optimizer/train.cpp`·`adam.hpp`의 Adam 경로에서 가져왔다. HNSW, 희소 상품 절단값, Exact 순위 보정, 그래프 및 지연시간 코드는 보고서 분석에 사용한 계산을 재사용한다. 사전 센서스와 예비 Exact 실험의 재현 경로는 위의 선정 통계 절에 있다.
