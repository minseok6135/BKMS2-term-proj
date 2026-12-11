# Reproduce the experiments from the reviews

The code uses four Amazon Reviews 2023 categories (Health, Toys, Patio, and Arts) to create the train, validation, and test splits, train BPR, and run Exact, HNSW, popularity, and follow-up diagnostics. The [archived measurements](../data/) and [PDF build instructions](../README.md) are available in the repository. In the commands below, `RAW` contains the compressed reviews, `WORK` holds splits and models, and `RESULT` holds experiment outputs. Run individual commands from `experiments/` unless otherwise noted. Run `reproduce.py` from the repository root for category selection, the original BPR comparison, and report verification. The experiments using a revised recommendation score and graph construction method have separate [fixed-reference](../runs/fixed-reference-20261207) and [search-path and latency](../runs/hybrid-path-latency) run records. Embeddings and per-user results are stored in the run directories.

## HNSW follow-up experiments and results

Rare items have 1–5 training reviewers, and common items have at least 6. We recommended ten items to each of 32,000 test users. Page numbers refer to the [experiment metrics summary](../docs/experiment-metrics-summary.pdf).

| Page | What was changed or traced | Result | Code | Results |
| --- | --- | --- | --- | --- |
| 2 | Neighbor proposals, acceptance, retention, and the similarity of replaced neighbors during graph construction | Weighted by Exact recommendation slots, rare and common items were proposed an average of 351 and 1,606 times, respectively. | [Build tracing](link_study/construction/run.py) | [Build statistics](../data/link_study/construction/construction_summary.csv) |
| 3 | Search paths for rare items selected by Exact and missed by HNSW | For 1,596 of the 1,940 sampled misses, search scored a predecessor without examining its neighbors. | [Trace and restoration](link_study/construction/restoration.py) | [Path counts](../data/link_study/construction/search_counts.csv) · [Restoration effects](../data/link_study/construction/restoration_effects.csv) |
| 4 | Neighbor limit `M` set to 32, 64, and 128 | Rare-item recovery against Exact rose from 58.7% to 68.4% and 73.2%. Future-review hits were 39, 36, and 37, summed over three runs. | [Neighbor-limit comparison](compare_m.py) | [Results by M](../data/m32_m64_m128_comparison.csv) |
| 5 | Restoration of dropped links | Restoring target links instead of other links from the same sources raised recovery by 5.31 percentage points for rare items and 2.13 points for common items. | [Link restoration](link_study/construction/restoration.py) | [Recovery by restoration condition](../data/link_study/construction/restoration_effects.csv) |
| 6 | Items entering and leaving the list for the three HNSW-only hits | In every case, a common item that was not a hit was replaced by a common item that was a hit. The removed items had 23, 17, and 35 training reviewers. | [Extra-hit audit](cutoff.py) | [Ranks and reviewer counts](../data/hnsw_only_case_rarity.csv) |

## Experiment with a revised recommendation score

The baseline research question concerns differences between Exact and HNSW by category under the same recommendation score. This separate experiment applies a revised score to both methods and evaluates how well each method predicts future reviews.

We used the same 32,000 test users and 10 recommendations per user, excluding items that users had already reviewed. **Hits** are recommendations matching a future review, averaged over the three runs. **Group precision** divides group hits by the number of recommendations from that item group, pooling the three runs. Overall precision is Precision@10.

| Method and score | Rare-item precision (hits) | Common-item precision (hits) | Overall precision (hits) |
| --- | ---: | ---: | ---: |
| Exact, original | 0.0011% (0.3) | 0.0040% (11.7) | 0.00375% (12) |
| Exact, revised | 0.1815% (152.3) | 0.6437% (1,519.7) | 0.5225% (1,672) |
| HNSW, original | 0.0015% (0.3) | 0.0043% (12.7) | 0.0041% (13) |
| HNSW, revised query score only | 0.0253% (26.3) | 0.1429% (308.3) | 0.1046% (334.7) |
| HNSW, revised graph and query score | 0.0971% (159.3) | 0.6533% (1,018.7) | 0.3681% (1,178) |

Precision improved for both item groups under both methods. With the revised score, Exact had 494 more total hits per run on average. HNSW had seven more rare-item hits per run on average and recommended more rare items. Exact had higher rare-item precision on its smaller set of rare-item recommendations.

The recommendation score favors items selected by users with similar review histories. For rare items, it also uses title and description similarity to items that the user reviewed. Exact evaluates the score for every candidate, and HNSW uses it for traversal. The last condition also uses reviewer overlap and text similarity when constructing the graph, with text applied when either endpoint is rare. For this comparison, `M` is 32 and the search width is 160.

[Exact comparison code](hnsw_exact_reference.py) · [Exact and HNSW results](../data/hnsw_exact_reference.csv) · [Per-seed hits and revised Exact slot counts](../data/hnsw_exact_reference_by_seed.csv) · [Original Exact slots by item group](../data/hnsw_indegree.csv)

[HNSW query routine](hnsw_direct_top10.py) · [Query score](native/hybrid_route.cpp) · [Revised query score results](../data/hnsw_direct_top10.csv) · [Graph builder](hnsw_hybrid_build.py) · [Graph construction score](native/hybrid_build.cpp) · [Revised query and graph results](../data/hnsw_hybrid_build.csv)

### How to read the metrics

| Metric | Denominator or unit | Observed result |
| --- | --- | --- |
| Rare-item recovery against Exact | Rare items in Exact's top 10 that also appear in HNSW's top 10 | 58.7% to 73.2% as `M` goes from 32 to 128 |
| Visited future rare items | Future rare-item reviews of catalog items whose item search encountered, out of 10,610 | 2.0% with the revised query score alone and 11.9% with the revised graph as well |
| Rare share of recommendations | Rare-item slots among the 320,000 final recommendations | 32.6% to 51.3% in the same comparison |
| Future-review hits and precision | Hits among the top 10 per user, with overall precision divided by 320,000 | 334.7 to 1,178.0 hits per run in the same comparison |

The recovery on page 4 is the average across the four categories. Its 39 future-review hits are summed over the three seeds, or 13 per run on average.

<details>
<summary>Rebuild result tables from stored measurements</summary>

Run from the repository root. These commands use the Python environment from the original runs and the stored splits and measurements in `work/rq1-all-history/` and `runs/`.

```bash
PYTHON=work/rq1-tutorial-venv/bin/python
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
"$PYTHON" experiments/compare_m.py --summarize --m-values 32 64 128 --out runs/m128 --previous runs/m32_m64
"$PYTHON" experiments/hnsw_direct_top10.py summarize
"$PYTHON" experiments/hnsw_hybrid_build.py report
```

The commands produce `runs/m128/summary.csv`, `data/hnsw_direct_top10.csv`, and `data/hnsw_hybrid_build.csv`, respectively. See [construction tracing and restoration](#construction-tracing-and-restoration) for the build and path tables.

</details>

<details>
<summary>Inputs and execution order for the search and graph experiments</summary>

1. **Inputs.** Use the training reviews, user splits, BPR models by seed, and original HNSW indices in `work/rq1-all-history/<category>/`. [Rare-item reviewer candidates](similar_reviewers.py) and [common-item reviewer candidates](dual_group_reviewers.py) provide review-based scores. `product_text_profiles` in the [product-text module](rare_product_text.py) builds TF-IDF vectors from the training catalog and user histories.
2. **Search preparation.** Run `prepare` in the [query scoring experiment](hnsw_hybrid_search.py) for each category. Validation selected a text weight of 32, recorded in `runs/hnsw_hybrid_search/selected.csv`. Use the [archived validation result](../data/hnsw_selected_text_weight.csv) to reproduce the same setting. [Separate results](../data/hnsw_hybrid_search.csv) cover the score experiment that fixes the number of rare-item slots.
3. **Build and evaluate.** The [native build command](native/build_hnsw.py) creates `route.so` for search and `build.so` for construction. Set `FAISS_SOURCE` to a Faiss v1.15.1 source directory and run the commands below from the repository root with the inputs prepared. The graph experiment's `build` and `evaluate` stages reuse completed seed outputs.

```bash
PYTHON=work/rq1-tutorial-venv/bin/python
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
# Text processing dependencies
"$PYTHON" -m pip install scipy==1.15.3 scikit-learn==1.6.1
"$PYTHON" experiments/native/build_hnsw.py "$FAISS_SOURCE"
mkdir -p runs/hnsw_hybrid_search
cp data/hnsw_selected_text_weight.csv runs/hnsw_hybrid_search/selected.csv
for category in Health_and_Household Toys_and_Games Patio_Lawn_and_Garden Arts_Crafts_and_Sewing; do
  "$PYTHON" experiments/similar_reviewers.py candidates --category "$category"
  "$PYTHON" experiments/dual_group_reviewers.py candidates --category "$category"
  "$PYTHON" experiments/rare_product_text.py catalog "$category"
  "$PYTHON" experiments/hnsw_hybrid_search.py prepare "$category"
  "$PYTHON" experiments/hnsw_direct_top10.py "$category"
  "$PYTHON" experiments/hnsw_hybrid_build.py build "$category"
  "$PYTHON" experiments/hnsw_hybrid_build.py evaluate "$category"
  "$PYTHON" experiments/hnsw_exact_reference.py "$category"
done
"$PYTHON" experiments/hnsw_direct_top10.py summarize
"$PYTHON" experiments/hnsw_hybrid_build.py report
"$PYTHON" experiments/hnsw_exact_reference.py report
```

Building the product catalog requires category review files `raw/<category>.csv.gz` and Amazon Reviews 2023 metadata `raw/meta_<category>.jsonl.gz`. The text input consists of titles and descriptions for items in the training catalog.

The [earlier candidate-addition experiment](../data/rare_product_text.csv) used product text to bring candidates in from outside HNSW. In the reviewer-enhanced HNSW experiments, the final list is selected from items visited by HNSW.

</details>

## Category census and pilot experiments

`historical_sources.json` records official URLs, file sizes, and SHA-256 checksums for the 33 raw category files. The census keeps the earliest review per user–item pair and holds out the last two items per user to measure training catalog size, rare-item share, and mean history length. The pilot uses a separate split and fixes each evaluation user's history to the first five items before averaging Exact Recall@10 over three seeds. `reconcile` evaluates the new Exact lists against future reviews from the main test split and records hits, precision, and recall alongside the corresponding archived values.

```bash
python fetch_sources.py --raw-dir "$RAW"
python historical.py census --raw-dir "$RAW" --work "$WORK" --out "$RESULT/historical"
python historical.py pilot --raw-dir "$RAW" --work "$WORK" --out "$RESULT/historical"
# Run after the main experiment's Exact stage has completed.
python historical.py reconcile --work "$WORK" --out "$RESULT/historical"
```

## Inputs and environment

- `sources.json` records the official McAuley Lab `benchmark/0core/rating_only` compressed CSV addresses, sizes, SHA-256 checksums, and reference census counts. Store the four files in one directory under their original names. They total 1,609,315,519 bytes. The pipeline reads `user_id`, `parent_asin`, and `timestamp` and does not apply a rating threshold.
- The census holds out the last two items for category selection. `train_interactions` in `sources.json` identifies the raw data using the census count. The actual number of training interactions in the main experiment comes from the newly generated `split.json`.
- The reference environment was Linux x86-64, Python 3.12.3, NumPy 2.1.3, DuckDB 1.4.3, faiss-cpu 1.15.1, and a C++17 `g++` toolchain. `requirements.txt` pins the scientific Python dependencies. CPU-pinned timings require the Linux affinity API. BLAS and Faiss search use one thread. The SQL split uses six threads and a 20 GB memory limit. Training keeps millions of users and 64-dimensional Adam parameters and moments in memory. Allocate RAM, DuckDB temporary space, and output storage accordingly.

```bash
python -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
RAW=/path/to/reviews
WORK=/path/to/new/work
RESULT=/path/to/new/results
python pipeline.py all --original-timing --raw-dir "$RAW" --work "$WORK" --results "$RESULT"
```

`all` executes the steps below in order, ending with the graph connectivity study. Validation and test popularity results and timings, the user history comparison, and the final report aggregates are described separately below. With the original models already available, begin after `prepare` and `train`. Use a new results directory to save new measurements alongside existing ones.

| `pipeline.py` stage | Inputs → outputs | Procedure |
|---|---|---|
| `compile` | `native/train.cpp`, `native/adam.hpp` → `WORK/bin/train` | Compile the original minibatch Adam BPR implementation with C++17. |
| `prepare` | `RAW/<category>.csv.gz` → `WORK/<category>/` | Keep the first review per user–item pair. Sort by timestamp and item ID for users with at least three distinct items. Use the first `min(floor(0.8n), n−2)` interactions for training and hold out the rest. Sample 2,000 validation and 8,000 disjoint test users with seed 20261118. |
| `train` | `users.i32`, `items.i32`, `offsets.i32` → `<category>/<seed>/adam/` | Train 64-dimensional BPR for 50 epochs on seeds 42, 43, and 44, with batch size 1,024, learning rate 0.01, and L2 coefficient 0.05. User rows have 64 dimensions and item rows have 65 including their bias term. |
| `exact` | `cohort.npz`, `adam/` → `<seed>/rankings.npz`, `evaluation.json` | Use the original Faiss `IndexFlatIP` method in batches of 2,000, returning the top 10 after excluding past items. Record checksums for the model and split. |
| `search` | Models and Exact lists → `RESULT/search/<category>/<seed>/` | Build HNSW (`M=32`, `efConstruction=40`) with fixed insertion order and one insertion thread. Evaluate widths 10, 20, 40, 80, 160, 320, and 480. `raw_overlap.csv` includes seen items. `sweep.csv` excludes seen items and includes future-review hits. `test_rankings.npz`, `test_timings_ns.npz`, and `test.csv` store the full test-panel timing run. The main report comparison uses width 160 for all four categories. |
| `rank` | `WORK` models, Exact output, `search/.../legacy.npz` → `RESULT/ranking/<category>/<seed>/` | Produce catalog-wide BPR and popularity ranks of held-out items, popularity top 10, common misses, and per-user metrics. Break ties by internal item ID. |
| `degree` | `WORK` and `RESULT/search` for all four categories → `RESULT/analysis/reviewer_degree_*.csv` | Group Exact slots by training reviewer count and compute recovery. Use thresholds 1, 3, 5, and 10, equal weights for Exact ranks 1–10, and cluster the standard error by user across seeds. Stored 95% intervals refer to unadjusted recovery differences. |
| `graph` | `hnsw.faiss`, training item IDs, Exact and HNSW lists → `RESULT/analysis/hnsw_indegree.csv` | Count distinct incoming neighbors at layer 0 after excluding self-links and duplicates. Report recommendation-slot-weighted and uniform catalog-item means. |
| `cutoff` | Model, `search`, and `ranking` → `RESULT/analysis/hnsw_only_cases.csv` | Audit the Exact rank, score at the 10th-place boundary, and displaced Exact rank for HNSW-only hits at width 160. Requery the same users at width 480. |
| `timing` | Model, graph, and popularity lists → `RESULT/balanced_latency/` | Run Exact, HNSW at all seven widths, and popularity for the same 288 test users per category. Warm up on 200 validation users, then measure three times per seed. Balance run positions and immediately preceding methods in every trial. |
| `link-study` | Model, graph, and test lists → `RESULT/link_study/{observation,intervention}/` | On the same 12 indices, match on incoming degree in the observational analysis and run target-link and control-link masking interventions. Use width 160. |

`prepare` accepts `--category`. `train`, `exact`, `search`, and `rank` accept optional `--category` and `--seed` arguments. For example, `python pipeline.py search --work "$WORK" --results "$RESULT" --category Toys_and_Games --seed 42` searches a single trained model. See `python pipeline.py --help` for options.

`train` records SHA-256 checksums for user and item weights and `training.csv` in `adam/fit.json`. The `train` and `exact` stages check these hashes on resume. An older `fit.json` without output hashes can be reused when `evaluation.json` verifies the weights for the same category, seed, and split. Otherwise, prepare a separate `WORK` and retrain. Start at `exact` for original weights saved without `fit.json`; the first evaluation records their hashes.

## Graph connectivity follow-up

After running `search` for all four categories and three seeds, run the follow-up alone with the command below. The observational analysis uses all ten Exact slots of the 8,000 test users. The intervention samples up to 40 slots per item group and rank per graph and compares the original graph, control-link masking, and target-link masking for the same slots.

```bash
python pipeline.py link-study --work "$WORK" --results "$RESULT"
```

`link_study/observational.py` computes slot and recovery counts by rank and incoming-degree bin and reports the gap before and after standardization. If `RESULT/analysis/hnsw_indegree.csv` exists, it cross-checks degree and recovery totals for the same graphs. `link_study/intervention.py` uses sample seed 20261206 and edge seed 20261207. It samples half of a target's incoming edges and finds control edges with the closest inner product from the same source. A pair is masked only when its score difference is within 10% of that source's neighbor score range. `trace_visits.py` checks whether search scores the target and compares the traced and untraced lists and scores in all three conditions.

If the complete slot data are available, use this command to recompute averages and 95% intervals. `link_study_slots/` contains intermediate user and item IDs. Report aggregates omit those IDs.

```bash
python link_study/reduce_intervention.py --input "$RESULT/link_study_slots" \
  --out "$RESULT/link_study/intervention" --replicates 2000
```

## Popularity and user history comparisons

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

Popularity ranks training items by descending count of distinct reviewers. The input contains each user–item pair once. Each category uses one deterministic ranking, filtered by the user's seen items. Repeated popularity queries measure runtime for that ranking. To compare history lengths, train additional models on the same users and future reviews, estimating user vectors with either the first five items or the full available history. To invoke the native trainer directly, use `train SPLIT_DIR OUTPUT_DIR SEED adam 50`.

When resuming a history comparison, `fit` verifies the three prepared training files and the evaluation histories and held-out items by SHA-256. It reuses a completed seed only when the category, seed, trainer hash, and per-user result hashes match. Use a new history output directory to run a changed trainer. To upgrade older outputs without training-input hashes, run `history.py prepare` with the same source data. It independently reconstructs the three expected inputs, verifies them against the original split, and records hashes so existing training can be resumed.

## Report aggregation

```bash
python report_results.py --work "$WORK" --results "$RESULT" --complete --out "$RESULT/report_data" --reference ../data
```

Use a new or empty output directory. `--complete` collects all inputs for the original reports, including the 33-category census, pilot experiments, popularity, user history, and HNSW link diagnostics. `comparison.csv` records comparisons against the archived aggregates. See [aggregate verification](aggregation.md) for running one category or individual stages.

## Run records and reproduction scope

- `WORK` stores splits and models. `RESULT` stores recomputed results. `cohort.npz` stores validation and test users in order, seen and future items, and offsets. Negative future item IDs mark items outside the training catalog. These items remain in the future-review recall denominator. Per-user rankings and timing arrays are intermediate output.
- `legacy.npz` reproduces the original progress report by retrieving extra candidates equal to the longest history in the category and then filtering. `sweep.csv` and the query-timing protocol instead retrieve `min(catalog size, 10 + user history length)` for each user and then filter. Raw top-10 lists are unfiltered. Search top-10 agreement and mean per-user future-review Recall@10 use different denominators.
- `--original-timing` runs four category jobs concurrently after building the HNSW indices, as done for the full panel on the original server. Each job uses one core and runs seeds 42, 43, and 44 in that order. For each test user it measures Exact, common width 160, and the auxiliary HNSW setting from the original run (width 320 for Health and 480 for the other categories) using the same ordering rule. The report compares common width 160. For a single-category diagnostic, `pipeline.py search` times Exact and width 160 by default. `timing` uses the separate balanced-order panel of 288 users. Hardware, load, caches, compiler, and Faiss build can change latency or ranks for near ties. The timer measures one query and filtering with user vectors ready. Query latency excludes training and index construction.
- The split SQL and flat Exact search follow the full-history path from `future.py`. BPR follows the Adam implementation from `optimizer/train.cpp` and `adam.hpp`. The HNSW, rarity thresholds, Exact rank adjustment, graph, and timing code reuse the report analysis procedures. See the census and pilot section above for reproduction of the preliminary experiments.

## Construction tracing and restoration

Use the original full-history splits, trained weights, Exact ranks, and `WORK/<category>/<seed>/hnsw.faiss`. Run from the repository root with `faiss-cpu==1.15.1`, a C++20 build of `g++`, and `FAISS_SOURCE` pointing at the Faiss v1.15.1 source tree. The compiler wrapper checks SHA-256 for both original instrumented source files.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
STUDY=experiments/link_study/construction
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

- Count directed layer-0 edges during construction. For edges from a newly inserted item to an existing item, count candidates in the final build search list and record which edges are accepted. In the reverse direction, count newly proposed reverse edges in existing neighbor lists and whether they are accepted. A score computed temporarily during search does not constitute a proposal. Aggregate the directions separately.
- Edge survival is retention after 50,000 further insertions. Apply every batch's changes at batch completion and include only edges observed for the entire interval. On natural eviction, compare the source's item-vector inner products with the displaced and surviving existing neighbors at the same replacement event. The score comparison requires at least one surviving neighbor.
- The catalog mean weights each product equally. The Exact-slot mean weights by test top-10 appearances. The overall summary averages 12 graphs. `matched_construction.csv` aligns the group distributions over common strata of Exact rank, insertion point in 5% steps, and upper-layer presence.
- Under the original model and width 160, sample 40 slots per item group and Exact rank from each graph before examining results. An **expansion** reads the item's layer-0 neighbors. **Scoring** is identified from the layer-0 entry point and expanded neighbor lists. Ordinary and instrumented Faiss searches must return bit-identical rankings and scores for every sample.
- The restoration experiment restores up to 32 target links known to have existed and been naturally dropped. Controls restore other dropped links from the same source with the closest inner product, within 10% of its current neighbor score range. The two conditions replace the same existing edge slots and repeat the same query. Samples without eligible edges retain their original weights. A separate reachability test covers targets the baseline never scored at layer 0. It swaps the original entry-point edge A→X with an existing B→target edge. Its control swaps the same A→X edge with another edge B→C. Incoming and outgoing degrees are preserved at each node. Samples without eligible swaps are counted separately.
- `restoration_effects.csv` shows target minus control recovery in percentage points. The estimator corrects sampling rates by rank and weights graphs equally. Intervals use 2,000 weighted bootstrap replicates clustered by user and item, with simultaneous category intervals in the overall summary. `search_counts.csv` shows unweighted sample counts. Intermediate user and item IDs and large trace logs remain in the local output directory.

### Observed results

All 12 archived graphs matched the rebuilt graphs in levels, entry points, and neighbor lists. We sampled 4,800 slots from each item group. All 1,940 rare targets missed by the original search had incoming links, and search expanded none of their predecessors. Search scored at least one predecessor without expanding it in 1,596 cases and scored none in the remaining 344. Moving an incoming link to the entry point while preserving every item's degree recovered all 1,940 targets. The matched control swap recovered three. This intervention changes graph routing with the target location known.

| Exact-slot-weighted mean across 12 graphs | Training reviewers 1–5 | Training reviewers 6+ |
| --- | ---: | ---: |
| Candidate edge proposals toward an item | 350.53 | 1,606.42 |
| Accepted proposals | 95.42% | 99.07% |
| Retention after 50,000 further insertions | 94.99% | 95.11% |
| Final incoming edges | 301.97 | 1,463.49 |

Rare items received fewer proposals on all 12 graphs. After matching for Exact rank, insertion point, and upper-layer presence, the groups still averaged 348.62 and 1,546.18 proposals. Retention differences varied in direction across graphs. Weighting catalog items equally reverses the proposal comparison, with 86.18 for rare items and 61.99 for common items. The table weights items by how often they occur in Exact recommendations.

Compared with restoring other dropped links from the same sources, restoring naturally dropped target links raised recovery by 5.31 percentage points for rare items and 2.13 points for common items. The difference in effects was 3.19 points (95% interval 0.18–6.40). The original recovery gap was 34.19 points and fell to 30.99 points after target restoration. Dropped paths contributed to part of the recovery gap. In replacement events with at least one surviving neighbor, the Exact-slot-weighted mean inner products for dropped and surviving neighbors were 2.98 and 2.92 for rare items and 2.30 and 2.19 for common items.

[Build statistics](../data/link_study/construction/construction_summary.csv) · [Sampled paths and control swaps](../data/link_study/construction/search_counts.csv) · [Natural link restoration](../data/link_study/construction/restoration_effects.csv) · [Rebuild verification](../data/link_study/construction/build_validation.csv). Compared with the preceding report's aggregates, the two groups' item and Exact-slot counts matched. The largest difference in mean incoming links per slot was 0.182.
