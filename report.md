# Amazon Reviews 2023: full-category preprocessing and descriptive census

**Status: COMPLETE.** 33 of 33 target categories have completed results; 0 categories currently have a failed status.

Report regenerated at 2026-11-16T14:10:03.870006+00:00. The target is the 33 named categories, excluding `Unknown`. A category is retained regardless of how many users have any particular history length.

## Research scope and data provenance

This census describes the data that may support a later comparison of exact and approximate nearest-neighbor recommendation retrieval. It does not train BPR, generate embeddings, create retrieval indexes, run Exact or ANN search, select an evaluation sample size or user split ratio, restrict the evaluation to selected history lengths, or choose final experimental categories. No recommendation quality, search accuracy, or retrieval speed was measured.

The source is the official [deduplicated 0-core rating-only release](https://amazon-reviews-2023.github.io/data_processing/0core.html), before the release's supplied train/validation/test splits. Each source category is processed in full, independently. Reviews are observed interactions; no rating-value filter, item-frequency filter, or 5-core filter is applied. The downloaded file URLs, byte sizes, SHA-256 digests, runtime environment, processing settings and category states are recorded in `manifest.json` and `config.json`.

## Shared preprocessing policy

For every user–item pair, keep the earliest timestamp. Sort each user's resulting unique items by ascending timestamp and then lexicographic item ID for equal timestamps. Retain users with at least three unique items. The last item is the test target, the preceding item is the validation target, and every earlier item is a training interaction. Training history length h is the number of unique training items left for that user. Users with one or two unique items are counted separately and excluded from all three retained-user splits.

The candidate catalog contains exactly the items appearing at least once in training. A validation or test target outside this catalog is a cold target. Each cold-target ratio uses retained users as its denominator, because each retained user has exactly one validation target and one test target. Invalid-row findings and processing disposition are preserved per category; parser errors and invalid required fields must be resolved rather than silently omitted.

## Category scale and item interaction distributions

Completed categories contain **501,418,380 source interactions**, **501,418,380 unique user–item interactions**, **46,093,805 retained category–user memberships**, and **198,675,244 training interactions**. The sums of raw users, raw items and training items are 217,782,234, 34,994,454 and 23,028,075, respectively. These are sums over independent categories, not globally deduplicated people or products.

Additional pair deduplication removed 0 records, and the minimum-three-unique-items policy excluded 171,688,429 category–user memberships.

The table uses training items as the denominator for both sparse-item ratios. CSV ratios are numeric fractions in [0, 1]; percentages below are a presentation conversion. Item means and medians count training interactions per item. The median is exact, including the arithmetic mean of the two middle degrees when the catalog size is even.

| Category | Raw interactions | Retained users | Training interactions | Training items | Degree = 1 | Degree ≤ 5 | Mean degree | Median degree |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Subscription_Boxes | 15,953 | 100 | 144 | 93 | 75.27% | 97.85% | 1.548 | 1 |
| Magazine_Subscriptions | 70,922 | 1,945 | 3,970 | 1,088 | 49.08% | 85.66% | 3.649 | 2 |
| Digital_Music | 128,763 | 4,260 | 15,840 | 14,123 | 91.96% | 99.80% | 1.122 | 1 |
| Gift_Cards | 149,886 | 3,076 | 5,728 | 515 | 29.51% | 67.38% | 11.122 | 3 |
| Health_and_Personal_Care | 488,188 | 2,873 | 8,136 | 3,779 | 63.30% | 91.64% | 2.153 | 1 |
| Handmade_Products | 656,096 | 10,826 | 19,111 | 14,762 | 84.62% | 98.89% | 1.295 | 1 |
| All_Beauty | 693,929 | 8,151 | 19,120 | 10,496 | 71.17% | 94.71% | 1.822 | 1 |
| Appliances | 2,103,990 | 61,791 | 104,816 | 25,876 | 53.38% | 86.02% | 4.051 | 1 |
| Amazon_Fashion | 2,474,375 | 76,755 | 157,490 | 109,485 | 81.32% | 98.14% | 1.438 | 1 |
| Musical_Instruments | 2,975,551 | 208,995 | 769,635 | 122,550 | 46.25% | 80.21% | 6.280 | 2 |
| Video_Games | 4,555,500 | 329,719 | 1,045,048 | 83,630 | 36.51% | 69.83% | 12.496 | 2 |
| CDs_and_Vinyl | 4,772,071 | 370,638 | 2,369,190 | 520,463 | 50.00% | 84.18% | 4.552 | 2 |
| Software | 4,828,480 | 409,555 | 1,412,176 | 59,551 | 38.79% | 72.47% | 23.714 | 2 |
| Industrial_and_Scientific | 5,116,105 | 308,845 | 921,288 | 200,813 | 54.21% | 84.56% | 4.588 | 1 |
| Baby_Products | 5,953,891 | 486,719 | 1,552,047 | 126,230 | 39.29% | 72.52% | 12.295 | 2 |
| Arts_Crafts_and_Sewing | 8,841,661 | 724,271 | 2,768,369 | 482,258 | 49.33% | 81.63% | 5.740 | 2 |
| Office_Products | 12,689,349 | 977,591 | 2,857,619 | 372,565 | 45.82% | 78.11% | 7.670 | 2 |
| Grocery_and_Gourmet_Food | 14,081,170 | 1,181,096 | 4,693,208 | 406,975 | 36.41% | 69.44% | 11.532 | 2 |
| Toys_and_Games | 16,052,440 | 1,418,454 | 5,102,138 | 574,737 | 39.50% | 73.03% | 8.877 | 2 |
| Patio_Lawn_and_Garden | 16,292,310 | 1,456,823 | 4,716,064 | 519,093 | 41.82% | 75.14% | 9.085 | 2 |
| Pet_Supplies | 16,597,408 | 1,577,625 | 5,851,641 | 343,516 | 37.60% | 69.92% | 17.035 | 2 |
| Movies_and_TV | 17,158,519 | 1,516,168 | 8,002,284 | 574,845 | 37.17% | 69.68% | 13.921 | 2 |
| Sports_and_Outdoors | 19,349,403 | 1,671,799 | 5,527,584 | 888,383 | 50.66% | 82.09% | 6.222 | 1 |
| Automotive | 19,692,836 | 1,861,527 | 8,406,189 | 1,366,671 | 49.53% | 82.02% | 6.151 | 2 |
| Cell_Phones_and_Accessories | 20,560,480 | 1,863,535 | 4,900,993 | 693,519 | 50.30% | 81.65% | 7.067 | 1 |
| Beauty_and_Personal_Care | 23,591,312 | 2,187,760 | 8,016,659 | 696,585 | 39.90% | 72.03% | 11.509 | 2 |
| Health_and_Household | 25,269,798 | 2,286,144 | 8,238,974 | 538,133 | 37.00% | 68.39% | 15.310 | 2 |
| Kindle_Store | 25,302,305 | 1,773,190 | 16,908,205 | 1,227,570 | 34.95% | 65.99% | 13.774 | 3 |
| Tools_and_Home_Improvement | 26,647,468 | 2,472,084 | 9,698,338 | 988,531 | 42.17% | 74.56% | 9.811 | 2 |
| Books | 29,139,329 | 2,492,838 | 14,509,262 | 3,037,732 | 51.90% | 84.52% | 4.776 | 1 |
| Electronics | 43,365,426 | 4,283,553 | 17,245,797 | 1,142,153 | 38.85% | 71.26% | 15.099 | 2 |
| Clothing_Shoes_and_Jewelry | 65,179,586 | 7,020,899 | 31,094,291 | 5,119,589 | 58.78% | 87.13% | 6.074 | 1 |
| Home_and_Kitchen | 66,623,880 | 7,044,200 | 31,733,890 | 2,761,766 | 43.36% | 75.81% | 11.490 | 2 |

The share of items with at most five training interactions ranges from **65.99%** in `Kindle_Store` to **99.80%** in `Digital_Music`. The singleton share ranges from 29.51% in `Gift_Cards` to 91.96% in `Digital_Music`. Training catalog sizes range from **93** (`Subscription_Boxes`) to **5,119,589** (`Clothing_Shoes_and_Jewelry`). These describe observed sparsity and scale; they do not establish a relationship with unmeasured retrieval outcomes.

## Full user history and evaluation capacity

`user_history_histogram.csv` contains every observed h for every completed category, without clipping or a history-length cap. `evaluation_capacity.csv` adds validation-warm, test-warm and both-warm user counts at each h. A warm target means that it occurs in the training catalog; it does not imply that a trained model has predicted it successfully.

Let C be training catalog size. Validation excludes the h training items already seen, so its candidate count is C − h. Test excludes those training items and the validation item if that validation item belongs to the training catalog, so its candidate count is C − h − 1(validation target is warm). The targets remain in the candidate set when warm because each user's retained items are distinct. The CSV provides minimum, maximum, mean and sum of candidate counts, counts with at least ten candidates, and counts that simultaneously have a warm target and at least ten candidates. These are measured capacities, not category acceptance criteria.

Across completed categories, observed h spans **1–4,367**. The most frequent exact length is **h = 1**, with **16,968,861** category–user memberships (36.81% of retained memberships). Counts at an exact h need not decrease monotonically; the full histograms and their survival curves show the actual support and tail.

The following exact lengths are descriptive reference points only. They do not specify the lengths to compare or a minimum evaluation population. A zero means no user at that exact length in the completed categories.

| Exact h | Categories with users | Users | Warm validation targets | Warm test targets | Validation candidates ≥ 10 | Test candidates ≥ 10 |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 33 | 16,968,861 | 15,980,127 | 15,872,971 | 16,968,861 | 16,968,861 |
| 2 | 33 | 9,025,840 | 8,512,171 | 8,444,499 | 9,025,840 | 9,025,840 |
| 5 | 32 | 2,397,233 | 2,257,388 | 2,238,048 | 2,397,233 | 2,397,233 |
| 10 | 33 | 596,170 | 559,096 | 554,807 | 596,170 | 596,170 |
| 20 | 30 | 105,628 | 98,534 | 97,765 | 105,628 | 105,628 |
| 50 | 26 | 7,551 | 7,006 | 6,912 | 7,551 | 7,551 |
| 100 | 23 | 1,037 | 947 | 925 | 1,037 | 1,037 |
| 4367 | 1 | 1 | 1 | 0 | 1 | 1 |

The full category-specific CSV remains the source for any later choice of history length or evaluation population; this cross-category sum does not imply users can be pooled across categories.

## Cold targets

Cold targets are counted separately for validation and test, using the corresponding category's retained-user count as denominator. A cold target is absent from the training candidate catalog and therefore unavailable to a retrieval evaluation restricted to that catalog. It is still retained in the census and capacity counts.

Categories below are ordered by test cold-target ratio (all category values are in `category_summary.csv`).

| Category | Retained users | Validation cold targets | Validation cold ratio | Test cold targets | Test cold ratio |
|---|---:|---:|---:|---:|---:|
| Digital_Music | 4,260 | 3,420 | 80.28% | 3,457 | 81.15% |
| Amazon_Fashion | 76,755 | 49,135 | 64.02% | 54,100 | 70.48% |
| Handmade_Products | 10,826 | 7,250 | 66.97% | 7,204 | 66.54% |
| All_Beauty | 8,151 | 4,599 | 56.42% | 4,956 | 60.80% |
| Subscription_Boxes | 100 | 57 | 57.00% | 56 | 56.00% |
| Health_and_Personal_Care | 2,873 | 1,330 | 46.29% | 1,494 | 52.00% |
| Appliances | 61,791 | 9,148 | 14.80% | 10,979 | 17.77% |
| Books | 2,492,838 | 300,906 | 12.07% | 373,403 | 14.98% |
| Industrial_and_Scientific | 308,845 | 38,066 | 12.33% | 41,886 | 13.56% |
| Magazine_Subscriptions | 1,945 | 232 | 11.93% | 239 | 12.29% |
| CDs_and_Vinyl | 370,638 | 35,864 | 9.68% | 39,564 | 10.67% |
| Arts_Crafts_and_Sewing | 724,271 | 65,481 | 9.04% | 71,618 | 9.89% |
| Automotive | 1,861,527 | 158,307 | 8.50% | 176,077 | 9.46% |
| Sports_and_Outdoors | 1,671,799 | 143,654 | 8.59% | 156,810 | 9.38% |
| Musical_Instruments | 208,995 | 15,382 | 7.36% | 17,574 | 8.41% |
| Office_Products | 977,591 | 68,668 | 7.02% | 81,976 | 8.39% |
| Cell_Phones_and_Accessories | 1,863,535 | 137,549 | 7.38% | 150,863 | 8.10% |
| Clothing_Shoes_and_Jewelry | 7,020,899 | 587,633 | 8.37% | 556,745 | 7.93% |
| Toys_and_Games | 1,418,454 | 75,123 | 5.30% | 95,207 | 6.71% |
| Patio_Lawn_and_Garden | 1,456,823 | 80,236 | 5.51% | 95,565 | 6.56% |
| Tools_and_Home_Improvement | 2,472,084 | 120,173 | 4.86% | 137,194 | 5.55% |
| Kindle_Store | 1,773,190 | 71,320 | 4.02% | 95,749 | 5.40% |
| Home_and_Kitchen | 7,044,200 | 302,979 | 4.30% | 346,334 | 4.92% |
| Baby_Products | 486,719 | 16,846 | 3.46% | 20,879 | 4.29% |
| Grocery_and_Gourmet_Food | 1,181,096 | 42,981 | 3.64% | 49,394 | 4.18% |
| Beauty_and_Personal_Care | 2,187,760 | 81,164 | 3.71% | 90,363 | 4.13% |
| Video_Games | 329,719 | 10,875 | 3.30% | 13,446 | 4.08% |
| Electronics | 4,283,553 | 133,961 | 3.13% | 166,928 | 3.90% |
| Movies_and_TV | 1,516,168 | 36,706 | 2.42% | 49,794 | 3.28% |
| Health_and_Household | 2,286,144 | 61,633 | 2.70% | 73,388 | 3.21% |
| Pet_Supplies | 1,577,625 | 39,398 | 2.50% | 45,768 | 2.90% |
| Gift_Cards | 3,076 | 73 | 2.37% | 57 | 1.85% |
| Software | 409,555 | 6,028 | 1.47% | 7,378 | 1.80% |

The highest observed validation cold-target ratio is 80.28% in `Digital_Music`; the highest test ratio is 81.15% in `Digital_Music`. These ratios describe catalog availability, not model performance.

## Verification

The synthetic test suite covers deduplication, timestamp ordering and item-ID ties, split assignment, cold targets, histograms, means, exact medians and ratios. The execution log is `evidence/synthetic_tests.log`; the full run is launched after that suite passes. Each completed category's `validation.json` records checks on the real full-category result. The required identities are:

- Item histogram counts sum to training catalog size; degree-weighted counts sum to training interactions.
- User history histogram counts sum to retained users; h-weighted counts sum to training interactions.
- Every retained user has one validation and one test record.
- A user's training, validation and test items do not overlap; split chronology follows the common order.

The recorded synthetic validation status is **passed** for 25 tests, with 0 failures and 0 errors. See `evidence/synthetic_tests.json` and `evidence/synthetic_tests.log` for the execution details and source fingerprints.

Independent verification of the **complete real `Subscription_Boxes` source** (15,953 rows) recorded **passed**, with **130 passing comparisons** and 0 failed comparisons. Independent in-memory Python reference: read every gzip CSV row, min timestamp per pair, Python tuple sort, Python sets/Counter/statistics.median. Production worker was not called. This is a full-category cross-check against an independent implementation, not a prefix or sample estimate and not an independent reimplementation of all 33 category runs. See `evidence/actual_census_independent_validation.json` for the exact source and implementation hashes and every comparison.

A separate audit of the saved census artifacts recorded **passed**, with **148,772/148,772 passing checks** and 0 failed checks across 33 category entries. Recorded audit method: Independent stdlib audit of saved results: complete histogram support, exact integer accounting, weighted median, warm/cold and candidate formulas, output SHA-256 and aggregate CSV equality. This audit recomputes accounting and distribution statistics from saved full-support results and checks result-file integrity; it does not independently rescan the original interaction rows. Source verification scope: Raw sources are not rescanned. Present source file byte sizes are checked against manifests; SHA-256 digests were computed during download and checked on pipeline resume. See [final_results_audit.json](evidence/final_results_audit.json) for the recorded status, every check outcome, timestamps and fingerprints.

Validation records are present for **33/33** completed categories. The machine-readable records contain the actual check outcomes; completion requires the worker checks to pass.

## Execution resources and storage

| Environment property | Recorded value |
|---|---|
| Host | b24 |
| Operating system | Linux-6.8.0-35-generic-x86_64-with-glibc2.39 |
| Python | 3.12.3 (main, Aug 31 2026, 10:18:26) [GCC 13.3.0] |
| CPU model | AMD EPYC 7502 32-Core Processor |
| Logical CPUs on host | 128 |
| Available CPU affinity count | 16 |
| Slurm CPUs per task | 16 |
| RAM available at capture | 486.24 GiB |
| Total host RAM | 503.71 GiB |
| DuckDB | 1.4.3 |

The sum of recorded per-category elapsed times across recorded attempts is **3,852.66 seconds** (1.07 hours); the precise timer scope is documented in `resource_usage.csv` and README.
The largest recorded category process peak RSS across recorded attempts is **9.58 GiB** (10,050,308 KiB). Cumulative resource columns include earlier attempts, including interrupted or failed attempts for which measurements were recovered. RSS is measured memory use, not reserved Slurm memory.
The largest recovered scheduler RSS measurement across recorded Slurm runs is **20.34 GiB** (21,331,336 KiB). The largest available category-process or scheduler measurement is **20.34 GiB** (21,331,336 KiB).
Cumulative recorded time for downloads: **2,157.15 seconds**.
Cumulative recorded time for category processing: **1,691.82 seconds**.
The orchestrator records **3,938.08 seconds** (1.09 hours) of actual total execution time across its invocations, including downloads and category processing.

The authoritative execution manifest records **10.59 GiB** (11,375,623,489 bytes) of production storage excluding the virtual environment and bytecode caches. This preserved measurement includes the retained original sources on GSDS; it remains applicable when this report is regenerated from a local copy of the small results.

Including the installed virtual environment and bytecode caches, the final GSDS regular-file snapshot totals **10.80 GiB** (11,596,660,603 bytes). Symlink targets are excluded.

The current report working tree contains **10.59 GiB** of regular-file bytes (11,375,637,455 bytes, measured during report generation; virtual environments, bytecode caches and symlink targets are not counted). This includes retained sources and intermediates when they are inside this working tree. A synchronized results copy can be smaller than the authoritative GSDS execution directory. `manifest.json` records the execution environment and resource policy. Categories run sequentially in separate worker processes so their working memory is returned between categories; no collection of all categories' preprocessed interactions is kept in RAM.

## Deliverables and regeneration

- `category_summary.csv`: full source/split sizes, excluded users and duplicate counts, training degree statistics and separate cold-target rates.
- `evaluation_capacity.csv`: every observed h, user and warm-target counts, candidate counts and capacity for ten recommendations; no pass/fail population threshold.
- `user_history_histogram.csv` and `item_degree_histogram.csv`: exact full-support discrete histograms.
- `resource_usage.csv`, `manifest.json`, `config.json` and category audit records: execution and provenance.
- `figures/`: matching PNG and SVG figures; numbered scatter markers map to the full category legend.

All ratio columns are dimensionless fractions in [0, 1], counts are integer observations, timestamps follow the source's millisecond representation, elapsed times are seconds, and process RSS is recorded in KiB. Undefined ratios for an empty denominator are recorded as null/empty, not zero.

Rebuild tables, figures and this report from completed category outputs without rereading source interactions:

```bash
python src/report.py --root .
```

For installation, the full census command and safe resume behavior, see `README.md`.

## Figures

![Fraction of training items with exactly one or at most five interactions.](figures/item_sparsity_by_category.png)

Fraction of training items with exactly one or at most five interactions.

![Training catalog and interaction counts, with logarithmic count axes.](figures/training_catalog_and_interactions.png)

Training catalog and interaction counts, with logarithmic count axes.

![Every observed user history length contributes to these exact survival curves; shared axis limits support comparison.](figures/user_history_distributions.png)

Every observed user history length contributes to these exact survival curves; shared axis limits support comparison.

![Every observed item degree contributes to these exact survival curves; shared axis limits support comparison.](figures/item_degree_distributions.png)

Every observed item degree contributes to these exact survival curves; shared axis limits support comparison.

![One point per category; sparse-item fraction on x and training catalog size on logarithmic y. The complete numbered legend identifies all categories.](figures/item_sparsity_vs_catalog_size.png)

One point per category; sparse-item fraction on x and training catalog size on logarithmic y. The complete numbered legend identifies all categories.

## Remaining experimental decisions

Evaluation population size, user split proportions (if any), compared history lengths and final experimental categories remain open for the next stage. The observed differences in data sparsity, catalog size, available users and cold-target rates can inform that design, but this census alone does not determine recommendation quality, Exact–ANN accuracy differences, or search latency.
