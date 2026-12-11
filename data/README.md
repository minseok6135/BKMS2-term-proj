# Measured results

These CSV summaries supply the tables and figures. See the [experiment methods and interpretation](../docs/experiment-methods-and-results.md) and [execution instructions](../experiments/README.md).

## Original BPR comparison

| Topic | Files |
| --- | --- |
| Category selection and pilot experiments | [Selection statistics](selection_census.csv) · [Pilot Exact](pilot_exact.csv) · [Full-history experiment](all_history_results/) · [Baseline reconciliation](baseline_reconciliation.csv) |
| Top-10 agreement and held-out review hits by search width | [Results by seed](ef_unseen_by_seed.csv) · [Summary](ef_unseen_summary.csv) · [Comparison at width 160](ef160_comparison.csv) · [Validation](search_validation.csv) · [Search settings](search_settings.csv) |
| Recovery by item group and incoming links | [Recovery](ef160_recovery_by_degree.csv) · [Rarity thresholds](reviewer_degree_thresholds.csv) · [Breakdown by reviewer count](reviewer_degree_detail.csv) · [Incoming links](hnsw_indegree.csv) |
| Recovery after matching rank and in-degree, and after blocking links to target items | [Observational summaries](link_study/observation/) · [Intervention summaries](link_study/intervention/) |
| Neighbor proposals, selection and retention, and search paths | [Graph construction measurements](link_study/construction/) · [Neighbor limit comparison](m32_m64_m128_comparison.csv) |
| Missed held-out reviews | [Hits unique to HNSW](hnsw_only_cases.csv) · [Reviewer counts of substituted items](hnsw_only_case_rarity.csv) · [Joint miss diagnostics](diagnostics.csv) · [Candidate availability](category_availability.csv) |
| Review history and popularity baseline | [Recommendation results by history](history_arms.csv) · [History length effects](history_effects.csv) · [Popularity](popularity.csv) · [Popularity histogram](popularity_histogram.csv) · [Category contrast](popularity_contrast.csv) |
| Search latency | [Baseline comparison](ef160_comparison.csv) · [Repeated measurements](timing_robustness.csv) · [Measurements with balanced execution order](balanced_latency.csv) |

## Follow-up experiments on recommendation scoring and graph construction

| Topic | Files |
| --- | --- |
| Exact hits under original BPR and the revised recommendation score | [Scoring summary](hnsw_exact_reference.csv) · [Results by category and seed](hnsw_exact_reference_by_seed.csv) |
| Graph comparison with fixed per-user Exact lists | [Design and results](fixed_score_graph/README.md) · [Recovery](fixed_score_graph/recovery.csv) · [Held-out review hits](fixed_score_graph/future_hits.csv) |
| Effects of shared reviewers and product text during graph construction | [Design and results](build_signal_ablation/README.md) · [Results by condition](build_signal_ablation/conditions.csv) · [Signal contributions](build_signal_ablation/effects.csv) |
| Latency and recovery, measured held-out review hits, and shuffled-text control | [Design and results](hybrid_path_latency/README.md) · [Path tracing](hybrid_path_latency/paths_by_seed.csv) · [Matched-latency interpolation](hybrid_path_latency/equal_time_interpolation.csv) · [Measured results at validation-selected search widths](hybrid_path_latency/selected_test.csv) |

List agreement uses all Exact recommendation slots as its denominator. Recovery by item group uses the Exact slots belonging to that group. A held-out review hit is a recommended item that the test user later reviewed. Recommendation Recall@10 averages, across users, the fraction of their held-out reviewed items found in the top 10.
