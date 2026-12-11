# Product text in HNSW search paths and at matched latency

The design fixes the four categories, seeds 42, 43, and 44, the hybrid Exact reference, the query score, and the rules for excluding previously reviewed items. We change only the information used to build the graph. For the same user and target item in the baseline, original-text, and shuffled-text graphs, we check whether search discovers any item with a layer-0 edge to the rare Exact target, whether it expands at least one such item, and whether it returns the target in the top 10. The denominator is all rare Exact recommendation slots. When the entry point is the target itself, the search can reach it without traversing an incoming edge. The instrumented search must return the same IDs and scores as the uninstrumented search.

For the control, we cyclically permute TF-IDF document rows within each category, matching items by reviewer count (exact counts for 1–5 reviewers and logarithmic bins for 6 or more) and bins of nonzero TF-IDF term counts. Each seed uses a fixed permutation. The query score uses the original documents in every condition. We test whether product text helps searches expand intermediates and recover targets compared with both controls.

Search latency is timed independently from graph construction and profile preparation. We set a budget for each category and seed using the baseline graph's median latency on validation queries at `efSearch=160`. The widest search setting that meets the budget on validation is selected for each graph. To select a width, we start with a wide grid, narrow the candidates, and measure again on a separate set of validation users. We run the four graphs on the same CPU core in a random order per query. The timing uses wall-clock time for the search call, including the Python wrapper, after profile setup.

The main test applies the settings selected on validation to the full test cohort and reports measured query time, recovery, held-out review hits, and whether the validation budget was exceeded. A separate panel of 480 test users supplies a latency–recovery curve across the same nine search widths. We interpolate linearly between the two measured test points that bracket the budget. The interpolated estimates compare performance at equal time and are reported separately from measurements at fixed settings.

## Search-path results

| Graph construction | Discovered an item linking to the target | Expanded such an item | Recovered the target in the final top 10 |
|---|---:|---:|---:|
| Baseline | 26.61% | 3.32% | 3.32% |
| Product text shuffled across items | 12.29% | 1.02% | 1.02% |
| Original product text | 75.78% | 68.81% | 68.81% |

The denominator is the same user's rare Exact recommendation slots for the same seed. We pool the three seeds within each category and give the four categories equal weight. Original product text increased both the expansion of items linked to the target and final recovery in every category relative to the baseline and shuffled-text controls. The expansion and recovery rates differ before rounding because the entry point in layer 0 can be the target itself.

Of 251,733 slots across all categories and seeds, original product text recovered 170,042 targets missed by the baseline and missed 2,294 targets recovered by the baseline. In 122,061 (71.8%) of the newly recovered slots, the baseline discovered no intermediate item linking to the target. In the other 47,981 slots (28.2%), it discovered such an item but never expanded one. In none of the newly recovered slots did the baseline score the target itself and still miss it. These path diagnostics use the fixed Exact top 10.

[Raw counts by seed](paths_by_seed.csv) · [Newly recovered and lost slots](paired_transitions.csv) · [Category-level 95% intervals with the three seeds grouped by user](paired_intervals.csv). Job IDs were 957003 for graph construction, 957015 for the instrumented build, 957016 for the independent synthetic check, 957017 for path tracing, and 957036 for aggregation.

## Recovery at matched search latency

Validation budgets ranged from 0.509 to 1.178 ms by category and seed. Interpolating between adjacent measurements in the test latency–recovery curves at those budgets gives rare-item recovery of 3.27% for the baseline and 70.68% for original product text. The mean improvement was 67.41 percentage points, with a range of 52.70–77.74 points across the 12 combinations.

| Graph | Rare recovery at matched latency (interpolated) | Common recovery at matched latency (interpolated) | Rare recovery at fixed settings (measured) | Test median latency within validation budget | Total held-out review hits (measured) |
|---|---:|---:|---:|---:|---:|
| Baseline | 3.27% | 10.91% | 3.32% | 4/12 | 332.7 |
| Reviewers only | 5.03% | 42.94% | 4.87% | 11/12 | 1,125.7 |
| Text only | 70.68% | 24.67% | 71.85% | 10/12 | 1,149.7 |
| Both | 72.14% | 27.60% | 72.65% | 11/12 | 1,241.7 |

We measured latency on GSDS c01. With settings fixed after validation, each seed evaluated four categories with 8,000 test users and ten recommendations per user. Held-out review hits are three-seed averages per 320,000 slots. For the four graphs at fixed settings, the median of the 12 combination-level test p50 values was 0.748 ms for the baseline, 0.741 ms for reviewers, 0.754 ms for text, and 0.753 ms for both. On test, the baseline exceeded the validation budget by at most 5.47% and the text graph by at most 2.42%. The estimates at matched latency come from the separate test panel. For measurements on the full cohort at fixed settings, we pool seeds within each category. For the interpolated results, we weight each category-seed estimate equally.

[Latency–recovery chart PDF](latency_recovery.pdf) · [Full-cohort measurements](selected_test.csv) · [Measured test curve points](test_curves.csv) · [Matched-latency interpolations](equal_time_interpolation.csv). The timing experiment ran as Slurm job 957031 and aggregation and PDF generation as job 957037. The research ledger run IDs for the tables and figures are `bkms-20261208-path-{42,43,44}` and `bkms-20261208-latency-{42,43,44}`. The original jobs were registered retrospectively when the new research ledger policy took effect, linking results to their execution code. [Path provenance](provenance/path/provenance.json) · [Latency provenance](provenance/latency/provenance.json)

The English figure and table labels use the original run values. Their provenance records link the original run artifacts and their checksums to the [archived commit](https://github.com/minseok6135/BKMS2-term-proj/tree/1d86e811993c2e70e898a82ce0c9add9db8fc43d/runs/hybrid-path-latency/ledger).
