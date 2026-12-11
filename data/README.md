# 실측 결과 파일

각 표와 그래프를 계산하는 데 사용한 CSV 집계다. [실험 방법과 해석](../docs/BKMS2_희소상품_HNSW_실험_방법과_결과.md)과 [실행 안내](../실험/README.md)를 함께 볼 수 있다.

## 기존 BPR 비교

| 내용 | 파일 |
| --- | --- |
| 카테고리 선정과 예비 실험 | [선정 통계](selection_census.csv) · [예비 Exact](pilot_exact.csv) · [전체 이력 실험](all_history_results/) · [기준 결과 대조](baseline_reconciliation.csv) |
| 탐색 폭별 Top 10 일치율과 미래 리뷰 적중 | [시드별 결과](ef_unseen_by_seed.csv) · [요약](ef_unseen_summary.csv) · [탐색 폭 160 비교](ef160_comparison.csv) · [검증](search_validation.csv) · [탐색 설정](search_settings.csv) |
| 상품군별 회수율과 유입 연결 수 | [회수율](ef160_recovery_by_degree.csv) · [절단값별 비교](reviewer_degree_thresholds.csv) · [리뷰어 수별 집계](reviewer_degree_detail.csv) · [유입 연결 수](hnsw_indegree.csv) |
| 유입 연결 수와 순위를 맞춘 비교, 표적 연결 차단 | [관찰 집계](link_study/observation/) · [개입 집계](link_study/intervention/) |
| 이웃 후보 제안·채택·유지와 검색 경로 | [구축 단계 집계](link_study/construction/) · [이웃 수 한도 비교](m32_m64_m128_comparison.csv) |
| 미래 리뷰를 놓친 사례 | [HNSW만 맞힌 사례](hnsw_only_cases.csv) · [교체된 상품의 리뷰어 수](hnsw_only_case_rarity.csv) · [공동 누락 진단](diagnostics.csv) · [후보 상품 가용성](category_availability.csv) |
| 과거 리뷰 이력과 인기순 비교 | [이력별 추천 결과](history_arms.csv) · [이력 길이 효과](history_effects.csv) · [인기순](popularity.csv) · [인기순 도수표](popularity_histogram.csv) · [카테고리 차이](popularity_contrast.csv) |
| 검색 시간 | [기본 비교](ef160_comparison.csv) · [반복 측정](timing_robustness.csv) · [실행 순서를 균형화한 측정](balanced_latency.csv) |

## 추천 점수 및 그래프 후속 실험

| 내용 | 파일 |
| --- | --- |
| 기존 BPR과 새 추천 점수의 Exact 적중 | [점수별 집계](hnsw_exact_reference.csv) · [카테고리·시드별 결과](hnsw_exact_reference_by_seed.csv) |
| 사용자별 Exact 목록을 고정한 그래프 비교 | [설계와 결과](fixed_score_graph/README.md) · [회수율](fixed_score_graph/recovery.csv) · [미래 리뷰 적중](fixed_score_graph/future_hits.csv) |
| 공통 리뷰어와 상품 텍스트를 그래프 구축에 반영한 효과 | [설계와 결과](build_signal_ablation/README.md) · [조건별 결과](build_signal_ablation/conditions.csv) · [신호별 기여](build_signal_ablation/effects.csv) |
| 시간–회수율, 실제 미래 리뷰 적중, 셔플 텍스트 대조군 | [설계와 결과](hybrid_path_latency/README.md) · [경로 추적](hybrid_path_latency/paths_by_seed.csv) · [동일 시간 보간](hybrid_path_latency/equal_time_interpolation.csv) · [검증에서 고른 탐색 폭으로 실측](hybrid_path_latency/selected_test.csv) |

목록 일치율의 분모는 Exact 추천 자리 수다. 희소·일반 상품군의 회수율은 해당 상품군의 Exact 추천 자리만 분모에 넣는다. 미래 리뷰 적중은 테스트에서 사용자가 실제로 리뷰한 상품과 겹친 추천 건수다. 추천 Recall@10은 사용자별 미래 리뷰 중 추천에 포함된 비율을 평균한다.
