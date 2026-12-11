# BKMS2 · Rare-item retrieval with HNSW

We measured how closely HNSW reproduces exact recommendation lists in the Health, Toys, Patio, and Arts categories of Amazon Reviews 2023. A rare item has one to five distinct reviewers in the training set. We changed the recommendation score and then the graph construction criteria, measuring the effect on held-out review hits and search latency.

## Project materials

| Resource | Contents |
| --- | --- |
| [Experiment methods and results](docs/experiment-methods-and-results.md) | Data splits, recommendation scoring, graph construction, search paths, and latency comparisons |
| [Final presentation with speaker notes](docs/presentations/bkms2-final-presentation-notes.pptx) · [Integrated presentation PDF](docs/presentations/bkms2-integrated-presentation.pdf) · [Integrated PowerPoint](docs/presentations/bkms2-integrated-presentation.pptx) | Presentation materials |
| [Experiment overview](docs/experiment-overview.pdf) · [Experiment metrics summary](docs/experiment-metrics-summary.pdf) | Baseline experiments and graph connection diagnostics |
| [Experiment code and instructions](experiments/README.md) · [Measured results index](data/README.md) | Reproduction steps and data underlying the tables and figures |

## Main findings

- With the original BPR score, HNSW recovered about 90% of the Exact top 10 overall. Rare-item recovery (45.71–72.14%) was lower than common-item recovery (93.06–95.14%) in each of the four categories. [Baseline BPR measurements](data/ef160_comparison.csv)
- With exact search fixed, changing the recommendation score increased held-out review hits from 12.0 to 1,672.0. These are three-seed averages per 320,000 recommendation slots. [Scoring comparison](data/hnsw_exact_reference.csv)
- Keeping the new Exact lists fixed, using product titles and descriptions to build the graph increased rare-item recovery from 3.27% to 70.68% at the same interpolated search latency. In the full test run, the graph using both text and shared reviewers produced the most held-out review hits (1,241.7). [Latency, search paths, and hits](data/hybrid_path_latency/README.md)

## Reproduction

Run the following commands from the repository root.

### Build the baseline reports from saved results

The build uses the archived measurements and fonts to recreate the integrated experiment report and one-page summary. The verification step checks the SHA-256 hashes.

~~~bash
python3 -m pip install -r requirements.txt
python3 -B build_reports.py --output-dir output
python3 verify_reports.py output
~~~

### Rerun the original BPR comparison from raw reviews

This workflow requires Linux and a C++17 compiler. It downloads and verifies the 33 review files (about 11.36 GB), then reruns category selection, chronological splitting, three-seed training, Exact, HNSW, popularity, and the baseline diagnostics. Omit `--download` if the raw files are already in `raw/`. Results are written to `runs/baseline-reproduction/`.

~~~bash
python3 -m pip install -r requirements.txt -r experiments/requirements.txt
python3 -B reproduce.py --download --raw-dir raw --run-dir runs/baseline-reproduction
~~~

See the [experiment instructions](experiments/README.md) for the environment and individual steps. The run writes replicate measurements and their comparison with the archived results to `report_data/comparison.csv`. Search latency depends on hardware and concurrent load.

### Rerun the revised scoring and graph experiments

| Stage | Code | Saved results |
| --- | --- | --- |
| Change the recommendation score and compute the new Exact top 10 | [Exact evaluation](experiments/hnsw_exact_reference.py) | [Hits by seed](data/hnsw_exact_reference_by_seed.csv) |
| Compare graphs against the fixed Exact lists | [Fixed-reference evaluation](experiments/fixed_score_graph.py) · [Signal ablation](experiments/build_signal_ablation.py) | [Fixed-reference results](data/fixed_score_graph/README.md) · [Graph ablation results](data/build_signal_ablation/README.md) |
| Trace search paths in graphs built with original and shuffled text | [Path tracing](experiments/hybrid_path_trace.py) | [Discovery, expansion, and recovery](data/hybrid_path_latency/paths_by_seed.csv) |
| Compare recovery at matched search latency and measure full-cohort outcomes | [Latency measurements](experiments/hybrid_latency.py) | [Latency and recovery chart](data/hybrid_path_latency/latency_recovery.pdf) · [Matched-latency estimates](data/hybrid_path_latency/equal_time_interpolation.csv) · [Full test measurements](data/hybrid_path_latency/selected_test.csv) |

The [fixed-reference experiments](runs/fixed-reference-20261207) and [search-path and latency experiments](runs/hybrid-path-latency) contain the Slurm scripts and records from the original GSDS runs. Rerunning them requires the training artifacts from the earlier stages, product metadata, and a Faiss build. Adjust the working paths in the scripts for your server. [Input and build instructions](experiments/README.md)
