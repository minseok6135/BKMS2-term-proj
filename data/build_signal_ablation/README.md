# Signal contributions to HNSW graph construction

Rare-item recovery increased from 3.32% to 69.91%. Averaging the two possible orders of adding the signals, product text contributed 65.46 percentage points (98.3%) and shared reviewers contributed 1.14 points (1.7%) of the total gain of 66.59 points. Text made the larger contribution in each of the four categories.

| Signal added during graph construction | Rare-item recovery relative to Exact | Common-item recovery relative to Exact | All held-out review hits | Rare-item held-out review hits |
|---|---:|---:|---:|---:|
| Neither | 3.32% | 10.63% | 332.7 | 25.0 |
| Shared reviewers only | 4.50% | 42.02% | 1,117.3 | 28.7 |
| Product text only | 68.81% | 20.88% | 1,075.7 | 161.0 |
| Both | 69.91% | 23.95% | 1,178.0 | 159.3 |

The average interaction between the two signals on rare-item recovery was −0.07 percentage points. Common-item recovery was highest with reviewers alone. Adding text to that graph reduced common-item recovery by 18.08 points. Total held-out review hits were highest with both signals. Of the 845.3 additional hits, the average contribution across the two addition orders was 443.5 hits for reviewers and 401.8 for text. Rare-item hits were 161.0 for text alone and 159.3 for both signals. The significance of that small difference was not tested.

## Comparison design

We fix the Exact top 10 for each user and seed. In the item-to-item graph construction score, reviewer cosine similarity and text cosine similarity can each be enabled or disabled. The BPR inner product is always used. The build weight is 32 for each enabled signal and 0 when disabled. Text applies only when at least one item on the edge has five or fewer training reviewers. The user-to-item search score uses both signals in all four conditions.

Recovery is the fraction of Exact top-10 slots in the item group that are also in the same user's HNSW top 10. We pool the three seeds within each category and give each category equal weight. To aggregate held-out review hits, we sum the counts across the four categories and average over the three seeds. The interaction is defined as both enabled minus reviewers only minus text only plus neither enabled. Each signal's allocated contribution is the mean of its incremental gain when added first and when added second. The contributions sum to the total gain.

We check that user IDs, Exact rarity labels, graph levels, entry points, and neighbor limits match. We also build a graph with both signals disabled using the custom builder and compare it with the previous BPR graph. When their edges differ, the control graph from the shared builder is used for comparison. We check a sample of saved recommendations against the existing graph with both signals and stop if a new condition returns a previously seen or duplicate item.

The control and previous baseline graphs had different adjacency arrays in all 12 category-seed combinations. Rare-item recovery and total held-out review hits were 3.32% and 332.7 in the control versus 3.33% and 334.0 in the previous baseline. Each seed evaluated 320,000 slots, with 10 recommendations for each of 8,000 test users per category.

## Results and reproduction

- [Recovery and held-out review hits by condition](conditions.csv) · [Standalone effects, incremental effects, and interactions](effects.csv) · [Raw counts by category and seed](counts.csv) · [95% intervals for rare-item recovery contributions](rare_paired_intervals.csv)
- [Evaluation code](../../experiments/build_signal_ablation.py) · [Aggregation code](../../experiments/build_signal_summary.py) · [Exact reference and data source](../fixed_score_graph/README.md). The run reuses the trained models, training splits, item insertion order, Exact recommendations, and the graph using both signals. Settings are `M=32`, `efConstruction=40`, and `efSearch=160`.
- GSDS P2 array job 955956 evaluated four categories and seeds 42, 43, and 44. Run the evaluation script from the category's working directory with the category and seed as arguments. Per-user recommendations and hits are saved to `runs/build_signal_ablation/<category>/<seed>/paired.npz`. Aggregation ran as job 955968. To reproduce it, run `experiments/build_signal_summary.py runs/fixed-reference-20261207 data/build_signal_ablation` from the repository root with the project Python environment.
- The 95% intervals are approximate intervals for differences in ratios within each category. The three seeds for each user are grouped together. These intervals measure test user sampling variability for the fixed models and graphs.
