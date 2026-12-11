# Where HNSW loses rarely reviewed products

We traced 1,940 rare products that HNSW missed in the baseline experiment. Every target had an incoming edge. In 1,596 cases, the search scored an item that led directly to the target and stopped without expanding its neighbors.

In the follow-up experiments, we first improved the recommendation score and then varied the HNSW neighbor selection criteria against the same reference lists. Connecting products with similar titles and descriptions increased **estimated rare-item recovery from 3.27% to 70.68% at matched search latency**. Among the four HNSW graphs, the one built with **shared reviewers and product text** produced the most held-out review hits. On the full test cohort, it averaged **1,241.7 hits per 320,000 recommendations**.

## Data and metrics

We selected four Amazon Reviews 2023 categories with about 500,000 training items apiece and similar mean review history lengths. We sorted each user's reviewed products chronologically and used the earlier history for training. We reserved at least the last two products to evaluate later reviews. Each category had 2,000 validation users and 8,000 separate test users. We excluded previously reviewed products and issued ten recommendations per user at test time. One run across the four categories produced 320,000 recommendations. We repeated the evaluation with the same users under training seeds 42, 43, and 44.

- A **rare item** has one to five distinct reviewers in the training set. A **common item** has six or more.
- **Recovery** measures whether HNSW finds the items that exhaustive search (Exact) recommends to the same user. Exact scores every candidate and takes the top 10. HNSW follows graph links and selects the top 10 from the candidates encountered. Rare-item recovery uses Exact's rare recommendation slots as its denominator. A product in three users' lists counts as three slots.
- A **held-out review hit** occurs when a user later reviews an item that the method recommended. Each result below specifies whether it is a three-seed **sum** or a three-seed **average per 320,000 recommendations**.

## Baseline experiments

### 1. Rare- and common-item recovery under the same recommendation score

We applied the same personalized BPR score, trained from historical reviews, to Exact and HNSW. We fixed the HNSW search width at 160 and calculated the overlap between the ten recommendations per user. We then split the Exact recommendation slots into rare and common items and measured recovery for each group.

| Category | Rare share of training items | Overall list agreement | Rare-item recovery | Common-item recovery |
| --- | ---: | ---: | ---: | ---: |
| Health and Household (Health) | 69.05% | 91.98% | 45.71% | 93.50% |
| Toys and Games (Toys) | 73.60% | 91.45% | 63.93% | 94.01% |
| Patio, Lawn and Garden (Patio) | 75.55% | 89.79% | 52.93% | 93.06% |
| Arts, Crafts and Sewing (Arts) | 81.99% | 91.22% | 72.14% | 95.14% |

HNSW missed rare items more often in every category. Health had 91.98% overall agreement even though rare-item recovery was only 45.71%. Rare items made up 69.05% of the training catalog but occupied 3.17% of the Exact recommendation slots. Overall agreement did not fall monotonically as the catalog's rare share increased across categories. The category-level 95th percentile (p95) search latency ranged from 1.19 to 1.54 ms for HNSW and from 15.87 to 21.82 ms for Exact. [Experiment overview, pages 4–8 and 15](experiment-overview.pdf) · [Results by category](../data/ef160_comparison.csv)

### 2. Where the gap appeared during graph construction and search

We first instrumented graph construction. We counted how often other products considered a target item as a neighbor, whether they selected that edge, and whether the edge remained after more insertions. The averages below weight each product by its frequency in Exact recommendation lists.

| Graph construction metric | Rare items | Common items |
| --- | ---: | ---: |
| Neighbor proposals per item | 351 | 1,606 |
| Share of proposed edges selected | 95.4% | 99.1% |
| Share of selected edges retained after 50,000 more items | 94.99% | 95.11% |
| Incoming edges per item in the completed graph | 302 | 1,463 |

The largest gap appeared at the **neighbor proposal** stage. After selection, both groups retained about 95% of their edges. The weighting also mattered. When each catalog item counted equally, rare items had 86 proposals per item and common items had 62. The 351 versus 1,606 comparison in the table weights items by their presence in Exact recommendations. [Graph construction summaries](../data/link_study/construction/construction_summary.csv)

We then traced **how far search progressed in the completed graph**. We sampled 4,800 rare Exact slots and examined the 1,940 that HNSW missed. An intermediate item is any item with an edge directly to the rare target.

- In **1,596 cases (82.3%)**, search scored an intermediate item without expanding its neighbor list. Its mean score was 1.90, compared with 2.43 for a competing candidate that search expanded first.
- In **344 cases (17.7%)**, search found no intermediate item leading to the target.

All 1,940 targets had incoming edges. Search scored the target itself in zero cases. In a separate analysis, the recovery gap was 35.24 percentage points after matching the Exact rank distributions of the two groups, and 19.32 points after also matching incoming degree distributions. Rare items were missed more often even at comparable degrees. [Experiment metrics summary, pages 2–3](experiment-metrics-summary.pdf) · [Raw search-path counts](../data/link_study/construction/search_counts.csv) · [Rank and degree standardization](../data/link_study/observation/standardized.csv)

### 3. Effects of increasing the neighbor limit and restoring particular edges

We rebuilt the graph at different neighbor limits (`M`) with the same recommendation score and search width. Recovery is the mean across the four categories. Hits are the sum over all four categories and three seeds.

| Neighbor limit | Rare-item recovery | Common-item recovery | Held-out review hits, three-seed sum |
| ---: | ---: | ---: | ---: |
| 32 | 58.7% | 93.9% | 39 |
| 64 | 68.4% | 96.0% | 36 |
| 128 | 73.2% | 97.0% | 37 |

Quadrupling the neighbor limit improved recovery of rare Exact recommendations. Held-out review hits fell from 39 to 37. [Results by neighbor limit](../data/m32_m64_m128_comparison.csv)

We also tested whether the **destination** of an edge mattered. Both conditions modified the same number of edges from the same source items. The intervention changed edges leading to the Exact targets, and the control changed edges leading to other items. Blocking target edges reduced recovery relative to the control by **12.97 percentage points** for rare items and **6.63 points** for common items. Restoring target edges pruned during construction increased recovery, relative to restoring the same number of comparably similar control edges, by **5.31 points** for rare items and **2.13 points** for common items. The intervention selected targets in advance to isolate the effect of edges that led to them. [Edge blocking](../data/link_study/intervention/group_summary.csv) · [Edge restoration](../data/link_study/construction/restoration_effects.csv)

### 4. Hits on future reviews under the original recommendation score

Under the baseline settings, **Exact had 36 hits and HNSW had 39**, summed over the three seeds. HNSW recovered all 36 Exact hits. In each of the three HNSW-only hits, an item ranked 11th or 12th by Exact moved into position 10 in HNSW's list. The displaced misses had 23, 17, and 35 training reviewers, respectively. **Each case replaced a common-item miss with a common-item hit.** [Ranks and reviewer counts for the substitutions](../data/hnsw_only_case_rarity.csv)

We examined held-out reviewed items that both methods missed even though the items were available in the training catalog. **99.77% ranked below 100 under the original model score.** We also tested popularity recommendations. The popularity baseline had higher mean per-user Recall@10 for held-out reviews than original Exact and HNSW in all four categories. For 4,972 user-category pairs with at least six past products, using the whole review history instead of just the first five raised the three-seed sum of held-out review hits **from 17 to 28**. These results motivated changing the user-level recommendation score before changing the search method. [Experiment overview, pages 12–14](experiment-overview.pdf) · [Ranks of jointly missed items](../data/diagnostics.csv)

## Follow-up experiments

### 5. Does changing the recommendation score improve held-out review hits?

We **compared both scores under Exact search** to hold retrieval fixed. The revised score adds signals from users with similar past review histories to the original BPR score. For rare candidates, it additionally incorporates title and description similarity to products the query user reviewed previously. For the same users, we scored every candidate under each rule and selected the top 10.

| Exact recommendation score | Rare-item hits | Common-item hits | Total hits | Hit rate per 320,000 recommendation slots |
| --- | ---: | ---: | ---: | ---: |
| Original | 0.3 | 11.7 | 12.0 | 0.00375% |
| With review history and product text | 152.3 | 1,519.7 | 1,672.0 | 0.5225% |

The counts are three-seed averages per 320,000 slots in each seed. With exhaustive search fixed, the revised score produced more held-out review hits. **The graph comparisons below fix the revised score and its per-user Exact top 10.** The rare-item recovery rate of 58.7% under the original score and the baseline rate of 3.32% in the next experiment refer to different Exact lists. [Hits by Exact score](../data/hnsw_exact_reference.csv) · [Fixed Exact reference and experimental conditions](../data/fixed_score_graph/README.md)

### 6. How much did reviewer information and product text contribute?

We changed **the score used to connect two products as neighbors during graph construction**. We first compared the original BPR graph with one rebuilt using shared reviewers and product text. With the query score and Exact lists fixed, rare-item recovery rose **from 3.33% to 69.91%**, and common-item recovery rose **from 10.63% to 23.95%**. Recovery improved for both groups in all 12 category-seed comparisons. [Graph comparison with fixed Exact lists](../data/fixed_score_graph/recovery.csv)

We then isolated the two signals. To the base BPR item-vector similarity, we added shared-reviewer overlap, TF-IDF similarity of titles and descriptions, or both. Text applies when at least one endpoint is rare. The four conditions use the same builder, item insertion order, neighbor limit of 32, construction width of 40, and search width of 160. Each condition selects ten recommendations from the candidates that HNSW visits. The 3.32% baseline below uses the baseline graph rebuilt by the common builder for all four conditions.

| Signal added during graph construction | Rare-item recovery | Common-item recovery | Total held-out review hits | Rare-item hits |
| --- | ---: | ---: | ---: | ---: |
| Neither | 3.32% | 10.63% | 332.7 | 25.0 |
| Shared reviewers | 4.50% | **42.02%** | 1,117.3 | 28.7 |
| Titles and descriptions | 68.81% | 20.88% | 1,075.7 | 161.0 |
| Shared reviewers and text | **69.91%** | 23.95% | **1,178.0** | 159.3 |

We pool recommendation slots across three seeds within each category and weight the four categories equally for recovery. Hits are three-seed averages per 320,000 recommendation slots. [Results for the four conditions](../data/build_signal_ablation/conditions.csv)

The measured gain can depend on the order in which we add the signals, so we average a signal's incremental effect when added first and second. Of the **66.59-point** gain in rare-item recovery, text accounted for **65.46 percentage points (98.3%)** and reviewers for **1.14 points (1.7%)**. Common-item recovery was highest with shared reviewers alone. Of the 845.3 additional **held-out review hits across all items**, the corresponding allocations were 443.5 for reviewers and 401.8 for text. [Signal contribution calculations](../data/build_signal_ablation/effects.csv)

### 7. How did product text change the search paths?

We reran search with path tracing for the **same rare Exact target** for each user and seed. We recorded whether HNSW discovered any intermediate item linking directly to the target, expanded at least one such neighbor list, and returned the target in the final top 10.

For the control graph, we shuffled titles and descriptions among products with similar numbers of reviewers and similar description lengths within each category. At query time, all three conditions used the original product descriptions to score results. The denominator for all three outcome columns is every rare slot recommended by Exact.

| Graph construction | Discovered an intermediate item | Expanded its neighbors | Returned the target in the top 10 |
| --- | ---: | ---: | ---: |
| Baseline | 26.61% | 3.32% | 3.32% |
| Shuffled titles and descriptions | 12.29% | 1.02% | 1.02% |
| Original titles and descriptions | **75.78%** | **68.81%** | **68.81%** |

Using the original descriptions to build links improved discovery and expansion of the intermediate items, letting search reach more targets. Reassigning descriptions to other products removed this effect. [Path trace counts by seed](../data/hybrid_path_latency/paths_by_seed.csv)

Of **251,733 rare slots** paired by user and item, text-based links newly recovered **170,042 slots** missed by the baseline and missed **2,294 slots** recovered by the baseline. The baseline paths for the 170,042 newly recovered slots ended at the following stages.

| Where the baseline search stopped | Newly recovered slots | Share of newly recovered slots |
| --- | ---: | ---: |
| Found no intermediate item linking to the target | 122,061 | 71.8% |
| Found such an item without expanding its neighbor list | 47,981 | 28.2% |

The 82.3% in the baseline report describes **the 1,940 sampled misses under the old score**. The 71.8% here describes **the 170,042 slots recovered with text under the new score**, specifically the share for which the baseline stopped before discovering an intermediate item. [Paired slot transitions](../data/hybrid_path_latency/paired_transitions.csv) · [Path trace provenance](../data/hybrid_path_latency/provenance/path/provenance.json)

### 8. Does rare-item recovery improve at matched search latency?

We randomized execution order for the four graphs on the same CPU core and timed each search call. We prepared user profiles in advance and excluded graph construction from timing. Each category and seed uses as its budget the **median validation latency** of the baseline graph at search width 160. The budgets ranged from 0.509 to 1.178 ms.

We measured nine search widths from 20 to 640 on a panel of 480 test users for each category-seed combination. We estimated recovery at the validation budget by interpolating linearly between the two test measurements on either side of that budget. The table averages the 12 estimates for four categories and three seeds with equal weight.

| Signal added during graph construction | Rare-item recovery at matched latency | Common-item recovery at matched latency |
| --- | ---: | ---: |
| Neither | 3.27% | 10.91% |
| Shared reviewers | 5.03% | **42.94%** |
| Titles and descriptions | 70.68% | 24.67% |
| Shared reviewers and text | **72.14%** | 27.60% |

Text alone increased rare-item recovery by an average of **67.41 percentage points** over the baseline. All 12 combinations improved, with gains of **52.70 to 77.74 points**. At matched latency, HNSW found about 71 of every 100 rare Exact recommendations with product text, up from about three with the baseline. [Measured latency–recovery curves](../data/hybrid_path_latency/test_curves.csv) · [Matched-latency interpolation](../data/hybrid_path_latency/equal_time_interpolation.csv)

### 9. Held-out review hits at search settings chosen on validation

For each graph, we fixed a **search width that met the validation latency budget** and evaluated all test users. These are measured results for 320,000 recommendations per seed, separate from the interpolated results above. The last column counts category-seed combinations whose measured median test latency stayed within the validation budget.

| Signal added during graph construction | Rare-item recovery, measured | Total held-out review hits, three-seed average | Within latency budget |
| --- | ---: | ---: | ---: |
| Neither | 3.32% | 332.7 | 4/12 |
| Shared reviewers | 4.87% | 1,125.7 | 11/12 |
| Titles and descriptions | 71.85% | 1,149.7 | 10/12 |
| Shared reviewers and text | **72.65%** | **1,241.7** | 11/12 |

The graph with both signals produced the most held-out review hits. With both signals, the graph produced **1,178.0 hits at fixed search width 160** and **1,241.7 hits at the search widths selected on validation**. [Full test cohort measurements](../data/hybrid_path_latency/selected_test.csv) · [Latency comparison provenance](../data/hybrid_path_latency/provenance/latency/provenance.json)
