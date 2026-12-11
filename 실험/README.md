# 원자료에서 실험 결과 재현하기

네 Amazon Reviews 2023 카테고리(Health, Toys, Patio, Arts)의 리뷰로 학습·검증·테스트 분할부터 BPR, Exact, HNSW, 인기순 및 후속 진단까지 계산하는 코드다. 원 측정 집계는 `../data/`에 있고 PDF 생성 명령은 `../README.md`에 있다. 아래 명령에서 `RAW`는 압축 리뷰, `WORK`는 분할·모델, `RESULT`는 실험 출력 디렉터리다. 개별 명령은 저장소의 `실험/`에서 실행한다. 카테고리 선정부터 기존 BPR 비교와 보고서 검산까지 일괄 실행하려면 저장소 최상위의 `reproduce.py`를 사용한다. 이후 추천 점수와 그래프 구축 기준을 바꾼 실험의 실행 기록은 [고정 Exact 기준](../runs/fixed-reference-20261207)과 [검색 경로·시간 비교](../runs/hybrid-path-latency)에 있다. 실행 중 생성한 임베딩과 사용자별 결과는 작업 폴더에 저장된다.

## 후속 HNSW 실험별 코드와 결과

희소상품은 학습 때 리뷰한 사람이 1~5명인 상품, 일반상품은 6명 이상인 상품이다. 같은 테스트 사용자 32,000명에게 10개씩 추천했다. 아래 쪽수는 [실험 지표별 요약 PDF](../docs/BKMS2_실험_지표별_요약.pdf) 기준이다.

| 쪽 | 바꾼 것 또는 추적한 것 | 확인한 결과 | 실행 코드 | 결과 CSV |
| --- | --- | --- | --- | --- |
| 2 | 그래프 구축 중 이웃 후보 제안·채택·유지와 교체된 이웃의 유사도 (원본 11쪽) | Exact 추천 자리를 기준으로 희소상품과 일반상품이 이웃 후보에 오른 횟수는 평균 351회와 1,606회였다. | [구축 추적](link_study/construction/run.py) | [구축 통계](../data/link_study/construction/construction_summary.csv) |
| 3 | Exact가 고른 희소상품을 HNSW가 놓친 검색 경로 | 표본 누락 1,940건 중 1,596건에서 중간 상품의 점수를 계산하고도 그 이웃까지 살펴보지 않았다. | [경로 추적·연결 복원](link_study/construction/restoration.py) | [경로 건수](../data/link_study/construction/search_counts.csv) · [복원 효과](../data/link_study/construction/restoration_effects.csv) |
| 4 | 이웃 수 한도 `M`을 32 → 64 → 128로 변경 | Exact 희소상품 회수율은 58.7% → 68.4% → 73.2%. 실제 리뷰 적중은 39 → 36 → 37건(3회 합계). | [연결 한도 비교](compare_m.py) | [M별 결과](../data/m32_m64_m128_comparison.csv) |
| 5 | 끊긴 연결 복원 (원본 11쪽) | 같은 출발점에서 다른 연결을 복원했을 때보다 대상 상품을 향한 연결을 복원했을 때 Exact 회수율이 희소상품에서 5.31%p, 일반상품에서 2.13%p 높았다. | [연결 복원](link_study/construction/restoration.py) | [복원 조건별 회수율](../data/link_study/construction/restoration_effects.csv) |
| 6 | 기존 HNSW만 맞힌 3건의 빠진 오답과 들어온 정답을 대조 | 세 건 모두 일반상품 오답이 일반상품 정답으로 바뀌었다. 빠진 오답의 학습 리뷰어 수는 각각 23명, 17명, 35명이었다. | [추가 적중 사례 추적](cutoff.py) | [교체 상품의 순위와 리뷰어 수](../data/hnsw_only_case_rarity.csv) |

## 추천 기준을 바꾼 별도 실험

사용자가 나중에 리뷰한 상품을 더 잘 맞힐 수 있는지 확인했다. RQ1은 같은 추천 기준에서 카테고리별 Exact·HNSW 성능 차이를 묻는다. 이 실험에서는 추천 점수 자체를 바꿔 두 방법에 적용했다.

같은 테스트 사용자 32,000명에게 이미 리뷰한 상품을 제외하고 10개씩 추천했다. **적중 건수**는 추천 목록과 실제 미래 리뷰가 일치한 횟수의 3회 평균이다. **상품군별 정확도**는 세 번의 실행을 합쳐 해당 상품군의 적중 건수를 그 상품군의 추천 건수로 나눈 값이다. 전체 정확도는 Precision@10이다.

| 방법과 추천 기준 | 희소상품 정확도 (적중) | 일반상품 정확도 (적중) | 전체 정확도 (적중) |
| --- | ---: | ---: | ---: |
| Exact · 기존 | 0.0011% (0.3건) | 0.0040% (11.7건) | 0.00375% (12건) |
| Exact · 변경 | 0.1815% (152.3건) | 0.6437% (1,519.7건) | 0.5225% (1,672건) |
| HNSW · 기존 | 0.0015% (0.3건) | 0.0043% (12.7건) | 0.0041% (13건) |
| HNSW · 검색 기준만 변경 | 0.0253% (26.3건) | 0.1429% (308.3건) | 0.1046% (334.7건) |
| HNSW · 그래프·검색 기준 변경 | 0.0971% (159.3건) | 0.6533% (1,018.7건) | 0.3681% (1,178건) |

두 방법 모두 희소상품과 일반상품의 정확도가 올랐다. 변경 후 전체 적중은 Exact가 회당 평균 494건 더 많았다. 희소상품에서는 HNSW가 평균 7건 더 맞혔지만 희소상품 자체를 더 많이 추천해서, 추천한 희소상품 중 맞힌 비율은 Exact가 더 높았다.

추천할 때는 과거 리뷰 이력이 비슷한 사용자가 고른 상품에 점수를 더했다. 희소상품에는 사용자가 전에 리뷰한 상품과 이름·설명이 얼마나 비슷한지도 반영했다. Exact는 이 점수로 전체 후보를 평가했다. HNSW는 같은 점수로 탐색했고, 마지막 조건에서는 그래프를 만들 때도 두 상품의 리뷰어가 겹치는 정도와 한쪽이 희소상품일 때의 텍스트 유사도를 반영했다. HNSW의 연결 한도는 32, 검색 폭은 160이었다.

[Exact 비교 코드](hnsw_exact_reference.py) · [Exact와 HNSW 비교 결과](../data/hnsw_exact_reference.csv) · [시드별 적중과 변경 후 Exact의 추천 자리 수](../data/hnsw_exact_reference_by_seed.csv) · [기존 Exact의 상품군별 추천 자리 수](../data/hnsw_indegree.csv)

[HNSW 검색 코드](hnsw_direct_top10.py) · [검색 점수](native/hybrid_route.cpp) · [검색 기준 변경 결과](../data/hnsw_direct_top10.csv) · [그래프 구축 코드](hnsw_hybrid_build.py) · [그래프 연결 점수](native/hybrid_build.cpp) · [그래프·검색 변경 결과](../data/hnsw_hybrid_build.csv)

### 지표 읽는 법

| 지표 | 무엇을 세나 | 측정값 |
| --- | --- | --- |
| Exact 희소상품 회수율 | Exact 상위 10개의 희소상품 중 HNSW 상위 10개에도 든 비율 | M=32 → 128에서 58.7% → 73.2% |
| 실제 희소상품 도달률 | 그래프에 있는 미래 희소상품 리뷰 10,610건 중 탐색 중에 해당 상품을 만난 비율 | 검색만 → 구축도 반영했을 때 2.0% → 11.9% |
| 추천 목록의 희소상품 비중 | 최종 추천 320,000자리 중 희소상품이 차지한 비율 | 같은 비교에서 32.6% → 51.3% |
| 실제 리뷰 적중·정확도 | 추천 10개와 미래 리뷰가 일치한 건수. 전체 정확도는 이 건수를 320,000으로 나눈 값 | 같은 비교에서 평균 334.7 → 1,178.0건 |

4쪽의 회수율은 네 카테고리 평균이다. 4쪽의 실제 적중 39건은 세 시드의 합계이며, 같은 기본 방식의 적중은 회당 평균 13건이다.

<details>
<summary>저장된 측정값으로 결과표 다시 만들기</summary>

저장소 최상위에서 실행한다. 아래는 작업 서버의 Python 환경과 `work/rq1-all-history/`, `runs/`에 저장된 분할·측정값을 사용한다.

```bash
PYTHON=work/rq1-tutorial-venv/bin/python
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
"$PYTHON" 실험/compare_m.py --summarize --m-values 32 64 128 --out runs/m128 --previous runs/m32_m64
"$PYTHON" 실험/hnsw_direct_top10.py summarize
"$PYTHON" 실험/hnsw_hybrid_build.py report
```

첫 명령은 `runs/m128/summary.csv`, 다음 두 명령은 각각 `data/hnsw_direct_top10.csv`, `data/hnsw_hybrid_build.csv`를 만든다. 구축·경로 표의 재집계는 아래의 ‘구축 과정 추적과 탈락 연결 복원’ 절을 따른다.

</details>

<details>
<summary>검색·그래프 실험의 입력과 실행 순서</summary>

1. **입력.** `work/rq1-all-history/<카테고리>/`의 학습 리뷰, 사용자 분할, 시드별 BPR 모델과 원래 HNSW 인덱스를 사용한다. [리뷰어 후보](similar_reviewers.py)와 [일반상품 리뷰어 후보](dual_group_reviewers.py)가 과거 리뷰 기반 점수를 공급한다. [상품 텍스트](rare_product_text.py)의 `product_text_profiles`가 학습 카탈로그와 사용자 이력으로 TF-IDF 벡터를 만든다.
2. **검색 준비.** [탐색 점수 실험](hnsw_hybrid_search.py)의 `prepare`를 카테고리마다 실행해 텍스트 벡터를 저장한다. 검증에서 선택한 텍스트 가중치는 `runs/hnsw_hybrid_search/selected.csv`의 32다. 공개한 [검증 결과](../data/hnsw_selected_text_weight.csv)로 같은 가중치를 재사용할 수 있다. 이 스크립트가 별도로 평가하는 희소상품 자릿수 고정 실험은 [별도 결과표](../data/hnsw_hybrid_search.csv)에 있다.
3. **빌드·평가.** [공통 빌드 명령](native/build_hnsw.py)이 검색용 `route.so`와 구축용 `build.so`를 만든다. `FAISS_SOURCE`에 Faiss v1.15.1 소스 디렉터리를 지정하고, 입력이 준비된 작업 서버에서 아래 명령을 실행한다. 그래프 실험의 `build`와 `evaluate`는 이미 완료한 시드의 출력을 재사용한다.

```bash
PYTHON=work/rq1-tutorial-venv/bin/python
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
# 텍스트 처리에 사용한 패키지
"$PYTHON" -m pip install scipy==1.15.3 scikit-learn==1.6.1
"$PYTHON" 실험/native/build_hnsw.py "$FAISS_SOURCE"
cp data/hnsw_selected_text_weight.csv runs/hnsw_hybrid_search/selected.csv
for category in Health_and_Household Toys_and_Games Patio_Lawn_and_Garden Arts_Crafts_and_Sewing; do
  "$PYTHON" 실험/similar_reviewers.py candidates --category "$category"
  "$PYTHON" 실험/dual_group_reviewers.py candidates --category "$category"
  "$PYTHON" 실험/rare_product_text.py catalog "$category"
  "$PYTHON" 실험/hnsw_hybrid_search.py prepare "$category"
  "$PYTHON" 실험/hnsw_direct_top10.py "$category"
  "$PYTHON" 실험/hnsw_hybrid_build.py build "$category"
  "$PYTHON" 실험/hnsw_hybrid_build.py evaluate "$category"
  "$PYTHON" 실험/hnsw_exact_reference.py "$category"
done
"$PYTHON" 실험/hnsw_direct_top10.py summarize
"$PYTHON" 실험/hnsw_hybrid_build.py report
"$PYTHON" 실험/hnsw_exact_reference.py report
```

상품 카탈로그를 만들려면 카테고리별 원본 리뷰 `raw/<카테고리>.csv.gz`와 Amazon Reviews 2023 상품 메타데이터 `raw/meta_<카테고리>.jsonl.gz`가 필요하다. 텍스트에는 학습 카탈로그 상품의 이름과 설명을 사용한다.

상품 텍스트로 외부 후보를 추가한 초기 실험은 [후보 추가 결과](../data/rare_product_text.csv)에 있다. 리뷰 정보를 반영한 HNSW 실험의 최종 추천은 HNSW 검색 중 만난 상품에서 직접 뽑았다.

</details>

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

## 구축 과정 추적과 탈락 연결 복원 (실험진행 PDF 11쪽)

원본 전체 이력 분할·학습 가중치·Exact 순위와 각 `WORK/<카테고리>/<시드>/hnsw.faiss`가 입력이다. 아래는 저장소 최상위에서 실행한다. Python은 `faiss-cpu==1.15.1` 환경이고 컴파일러는 C++20 g++이다. Faiss v1.15.1 소스 트리 경로를 `FAISS_SOURCE`에 지정한다. 컴파일 시 계측할 두 원본 파일의 SHA-256을 확인한다.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
STUDY=실험/link_study/construction
WORK=work/rq1-all-history
OUT=runs/construction
mkdir -p "$OUT"
python "$STUDY/build_trace.py" "$FAISS_SOURCE" "$OUT/trace.so"
for cat in Health_and_Household Toys_and_Games Patio_Lawn_and_Garden Arts_Crafts_and_Sewing; do
  for seed in 42 43 44; do
    for stage in build search; do
      python "$STUDY/run.py" "$stage" --work "$WORK" --out "$OUT" --lib "$OUT/trace.so" --category "$cat" --seed "$seed"
    done
  done
done
python "$STUDY/summarize.py" "$OUT" "$OUT/summary"
python "$STUDY/matched.py" "$WORK" "$OUT" "$OUT/summary/matched_construction.csv"
```

- 구축 중 0층의 방향 있는 연결을 센다. 신규 상품에서 기존 상품으로 향하는 연결은 구축 탐색의 최종 후보 목록에서 제안을 세고 그 뒤 실제 채택을 기록한다. 반대 방향은 기존 상품의 이웃 목록에 새로 제안된 역방향 연결과 그 채택을 센다. 상품이 탐색 중 잠깐 점수만 계산된 경우는 후보 제안에 포함하지 않는다. 두 방향을 따로 집계한다.
- 연결 생존은 채택 후 상품 50,000개가 더 삽입될 때까지의 유지 여부다. 모든 배치의 변경은 배치 완료 시점에 반영하고, 50,000개를 더 관측할 수 있었던 연결만 분모로 쓴다. 자연 탈락 때에는 같은 출발점의 그 교체에서 살아남은 기존 이웃과 밀려난 기존 이웃의 상품 벡터 내적을 비교한다. 잔존 이웃이 하나 이상 있는 교체만 이 점수 비교에 들어간다.
- 카탈로그 평균은 상품 하나당 가중치 1, Exact 추천 자리 평균은 테스트의 상위 10개 등장 횟수를 가중치로 쓴다. 전체 요약은 12개 그래프의 평균이다. `matched_construction.csv`는 Exact 순위·삽입 시기(5% 단위)·상위층 존재 여부의 공통 구간에서 두 그룹의 분포를 같게 한 결과다.
- 원래 정해진 모델과 검색 폭 160에서, 그래프마다 Exact 순위별로 상품군당 40자리를 결과를 보기 전에 추출한다. 검색 경로에서 **확장**은 해당 상품의 0층 이웃 목록을 실제 읽은 사건이고 **점수 계산**은 0층 진입점과 확장한 이웃 목록으로 확인한다. 표본마다 Faiss의 일반 검색과 계측 검색의 순위와 점수가 비트 단위로 같아야 한다.
- PDF 11쪽의 복원에서는 원래 존재했다가 실제 탈락한 표적 연결을 최대 32개 복원한다. 대조 조건은 각 출발점에서 자연 탈락했던 다른 연결 중 출발점과의 내적 점수가 가장 가까운 것을 복원한다(허용 차이 ≤ 현재 이웃 점수 범위의 10%). 양쪽에서 같은 기존 연결 자리를 교체하고 같은 질의를 재실행한다. 적격 연결이 없는 표본도 원래 가중치로 포함한다. 별도 도달 실험은 원 검색이 0층에서 점수를 계산하지 못한 표적에 한해 원래 진입점 A의 연결 A→X와 기존 출발점 B의 연결 B→표적을 서로 바꾼다. 대조 조건은 같은 A→X와 B의 다른 연결 B→C를 바꾼다. 출발점·도착점마다 연결 수를 모두 보존하고 연결 위치의 효과를 본다. 교환할 연결이 없는 표본은 이 실험에서 따로 센다.
- `restoration_effects.csv`의 효과는 대상 복원과 대조 복원의 회수율 차이(%p)다. 순위별 추출률을 보정하고 그래프마다 같은 비중을 준다. 구간은 사용자·상품을 군집으로 한 2,000회 가중 부트스트랩이며 전체에는 카테고리별 동시구간을 사용한다. `search_counts.csv`는 가중치 적용 전 표본 건수다. 사용자·상품 식별자가 든 중간 기록과 대용량 이벤트 로그는 로컬 출력 폴더에만 저장한다.

### 이번 실행에서 확인한 결과

로컬에 보관된 네 카테고리 × 세 학습 시드의 그래프 12개 모두 재구축한 그래프와 층·진입점·이웃 목록이 일치했다. 두 상품군에서 4,800자리씩 추출했다. 원 검색이 놓친 희소상품 1,940자리 모두 표적을 가리키는 연결이 있었고, 해당 출발점을 확장한 경우는 0건이었다. 1,596자리에서는 출발점 하나 이상에 점수를 매기고도 그 이웃 목록을 열지 않았다. 나머지 344자리는 출발점에 점수도 매기지 않았다. 기존 연결을 진입점으로 옮겨 각 상품의 연결 수를 보존하면 1,940자리 모두 회복됐고, 대응하는 대조 교환은 3자리만 회복했다. 이는 정답 위치를 아는 상태에서 경로를 바꿔 본 원인 진단이다.

| Exact 추천 자리에 등장한 상품의 12개 그래프 평균 | 학습 리뷰어 1~5명 | 학습 리뷰어 6명 이상 |
| --- | ---: | ---: |
| 상품을 향한 연결 후보 제안 횟수 | 350.53 | 1,606.42 |
| 제안 대비 채택 비율 | 95.42% | 99.07% |
| 채택 후 상품 50,000개 추가 시점의 연결 유지율 | 94.99% | 95.11% |
| 최종 유입 연결 수 | 301.97 | 1,463.49 |

12개 모두에서 희소상품에 연결 제안이 적었다. Exact 순위·삽입 시기·상위층 유무를 맞춘 뒤에도 제안은 348.62회와 1,546.18회였다. 유지율 차이는 그래프마다 방향이 달랐다. 카탈로그의 상품을 하나씩 세면 희소상품의 제안은 86.18회, 나머지는 61.99회로 순서가 바뀐다. 위 표는 실제 Exact 추천에 자주 등장한 상품에 그만큼 가중치를 준 결과다.

자연 탈락한 표적 연결을 복원하자 같은 출발점의 다른 탈락 연결을 복원한 대조 조건보다 회수율이 희소상품에서 5.31%p, 나머지 상품에서 2.13%p 올랐다. 효과 차이는 3.19%p(95% 구간 0.18~6.40%p)였다. 원래 두 그룹의 회수율 격차는 34.19%p, 표적 복원 후에는 30.99%p였다. 이 개입은 탈락한 경로가 격차의 일부에 기여했음을 보여준다. 동일한 교체에서 기존 이웃이 한 개 이상 살아남았을 때, Exact 자리로 가중한 탈락 이웃과 잔존 이웃의 평균 내적은 희소상품에서 2.98과 2.92, 나머지에서 2.30과 2.19였다.

[구축 통계](../data/link_study/construction/construction_summary.csv) · [표본 경로와 대조 교환](../data/link_study/construction/search_counts.csv) · [자연 탈락 연결 복원](../data/link_study/construction/restoration_effects.csv) · [재구축 검산](../data/link_study/construction/build_validation.csv). 이전 보고서의 집계와 대조했을 때 두 그룹의 상품 수와 Exact 자리 수는 일치했고, 자리당 평균 연결 수 차이는 최대 0.182개였다.
