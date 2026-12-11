# HNSW graph construction with a fixed Exact reference

We fixed the Exact top 10 calculated with the revised recommendation score. The original BPR graph recovered common items more often than rare items. The graph rebuilt with reviewer information and product text recovered rare items more often. This ordering reversed in all 12 comparisons across the four categories and three seeds. Recovery improved for both item groups.

| Category | Rare-item recovery, original → revised | Common-item recovery, original → revised |
|---|---:|---:|
| Health | 0.83% → 60.11% | 8.64% → 17.17% |
| Toys | 3.72% → 73.30% | 9.67% → 28.19% |
| Patio | 1.72% → 68.30% | 10.05% → 22.74% |
| Arts | 7.03% → 77.95% | 14.19% → 27.70% |
| Unweighted mean across categories | 3.33% → 69.91% | 10.63% → 23.95% |

Each of 8,000 test users per category received ten recommendations for each of three seeds. A category's denominator is the number of Exact top-10 slots for that item group across all three seeds. The numerator is the number HNSW recovered for the same user and seed. In Health, both conditions had 40,160 rare-item slots. HNSW recovered 334 with the original graph and 24,140 with the revised graph. Average list agreement across both item groups rose from 8.73% to 36.20% across the four categories. [Numerators and denominators by seed and item group, with paired 95% intervals by category](recovery.csv)

Held-out review hits per 320,000 recommendation slots averaged 334.0 for the original graph, 1,178.0 for the revised graph, and 1,672.0 for Exact using the same score. Rare-item hits were 26.0, 159.3, and 152.3, respectively. The revised graph reproduced the archived numbers of Exact rare and common slots and the recovered counts in all 12 combinations. Total hits with the original graph differed slightly between the earlier measurement (334.7) and this rebuild (334.0). The cause remains undetermined. [Held-out review hits](future_hits.csv) · [Earlier measurements](../hnsw_hybrid_build.csv)

## Conditions and reproduction

- We regenerated the splits and trained BPR for 50 epochs on the original Amazon Reviews 2023 reviews for Health, Toys, Patio, and Arts with seeds 42, 43, and 44. Product titles and descriptions came from the official McAuley-Lab release at revision `2b6d039ed471f2ba5fd2acb718bf33b0a7e5598e`. We verified the release hashes by category.
- Both conditions used Faiss 1.15.1, `M=32`, `efConstruction=40`, `efSearch=160`, the same vectors, insertion order, entry point, item levels, and rules for excluding previously reviewed items. The search-time reviewer bonus and rare-item text weight remained 32 each. The revised graph uses item-to-item reviewer similarity and text similarity for edges with at least one rare endpoint. This experiment evaluates the combined effect of these build signals.
- Both graphs were compared with the same exhaustive recommendation list, computed once per user and seed. We checked scores for HNSW results against the full-catalog scores for the same user. The category-level intervals are approximate paired 95% intervals for differences in ratios, calculated by grouping each user's three seeds. The scope of this experiment was the four categories at the specified search width. [Fixed-reference evaluation](../../experiments/fixed_score_graph.py) · [Aggregation](../../experiments/fixed_score_summary.py)
- The GSDS run directory `runs/fixed-reference-20261207/` held 12 rebuilt models, 24 graphs, per-user Exact and HNSW recommendation IDs, and run logs. Run `fixed_score_graph.py CATEGORY SEED` from the working directory for the category. Run `fixed_score_summary.py runs/fixed-reference-20261207 data/fixed_score_graph` at the repository root to aggregate results. The base commit was `522e2f1`. Slurm evaluation arrays were `955870, 955871, 955872, 955883`. Aggregation and checks against earlier results used jobs `955885, 955905`.
