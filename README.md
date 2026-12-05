# Amazon Reviews 2023: full 33-category preprocessing census

네 카테고리의 Exact·HNSW·인기순 추천을 비교한 최종 국문 보고서와 한 장 요약은 동봉한 실험 집계로 재현할 수 있습니다. [최종 보고서 재현 코드와 실행 안내](reproduction/README.md)

유입 연결 수를 맞춘 관찰 비교와 표적 연결 차단 실험은 탐색 폭 160에서 같은 12개 HNSW 그래프를 사용했습니다. [후속 실험 실행 안내](reproduction/실험/README.md#그래프-연결-후속-실험) · [집계 CSV](reproduction/data/link_study)

This directory contains the preprocessing and descriptive-statistics stage for
the BKMS project. The authoritative full-data execution directory is
`gsds:/home/s2/minseokkang/BKMS/amazon_2023_census`. The local BKMS directory
contains the same code and a synchronized copy of results, figures and evidence;
the large original data files remain on GSDS.

No model training, embeddings, Exact/ANN search, evaluation-user sampling,
history-length selection, minimum evaluation population, or final category
selection is performed.

The submission script requests one GSDS P2 node, 16 CPU threads, 128 GiB RAM,
12 hours, and no GPU. DuckDB has a separate 48 GB memory budget. Categories run
sequentially in fresh processes; temporary disk tables are removed on success.
Only verified complete sources are processed. No category is sampled or cut.

## Installation

Use Python 3.10 or later. The actual GSDS run uses Python 3.12.3. On systems
with ensurepip, use `python3 -m venv .venv` then install `requirements.txt`.
GSDS did not provide ensurepip, so the reproducible bootstrap is:

```bash
python3 -m venv --without-pip .venv
mkdir -p evidence
curl -fsSL https://bootstrap.pypa.io/pip/pip.pyz -o evidence/pip.pyz
.venv/bin/python evidence/pip.pyz install -r requirements.txt
.venv/bin/python evidence/pip.pyz freeze > requirements-lock-gsds.txt
sbatch run_gsds.sbatch
```

`run_gsds.sbatch` has the actual GSDS work path in its `--chdir` and `--output`
directives. Adjust those paths when reproducing in another directory. The
lockfile records all transitive package versions from the actual execution.

## Resume and monitoring

From the current workstation, the explicit GSDS connection command is:

```bash
ssh -F /dev/null -i "$HOME/.ssh/id_gsds" -p 22555 minseokkang@147.47.200.188
cd /home/s2/minseokkang/BKMS/amazon_2023_census
```

This uses the existing GSDS key and endpoint. The explicit options avoid the
current workstation's system SSH include ownership error and local port override;
no global SSH configuration was changed.

Submit `run_gsds.sbatch` again to resume. The runner uses an exclusive lock and
refuses concurrent writes. Completed categories are verified using the source
SHA-256, configuration and worker fingerprints, and result SHA-256 values.
Only incomplete/failed categories are processed again. Never edit `config.json`
or `src/worker.py` inside an existing census: a changed policy requires a new
work directory. Download/plot/orchestration fixes do not change preprocessing.

```bash
squeue -u "$USER"
tail -f logs/slurm-JOBID.out
.venv/bin/python -c 'import json; from collections import Counter; m=json.load(open("manifest.json")); print(Counter(x["status"] for x in m["categories"].values()))'
```

Failed categories remain in the manifest with the error, traceback, worker log,
and invalid-row diagnostics. Corrupt/malformed CSV, blank required IDs, and
non-integer/out-of-range timestamps fail the category rather than dropping rows.
A failed download is retried; its partial bytes are never treated as complete.
Downloads use up to twelve disjoint byte-range connections for one file, with
ETag/Last-Modified, Content-Range and length checks. A source provenance sidecar
is committed before the completed file is published, so interrupted downloads
can resume safely. An existing file with no trusted manifest/sidecar is refused;
preserve/move such an unverified file before retrying.
Interrupted runtime is measured through the last saved checkpoint; an abrupt
termination can leave an explicitly unmeasured tail until the next checkpoint.

## Rebuild results without reading the interaction files

```bash
.venv/bin/python src/report.py --root "$PWD"
```

To export the existing English Markdown report as `report.pdf` on the current
Ubuntu workstation, run `python3 src/export_pdf.py --root "$PWD"`. PDF export
uses the installed system packages `python3-reportlab`, `python3-gi`,
`python3-cairo`, `gir1.2-rsvg-2.0`, and `poppler-utils`. Text uses A4 pages,
wide tables use landscape A4, and the five SVG figures retain their native
dimensions and vector text so their full-category labels remain readable when
zoomed. Exporting the PDF does not rerun the census or change `report.md`.

The matching Korean translation is `report_ko.md`, with Korean table headings
and figure labels in `figures/ko/`. Export it with
`python3 src/export_pdf.py --root "$PWD" --language ko` to create `report_ko.pdf`.
The original English report and PDF remain separate. The Korean PDF embeds
the supplied Regular/Bold subsets in `assets/fonts/`; see that directory for
font provenance and the SIL Open Font License. Regenerating a subset after
changing Korean text uses an existing local fontTools installation and the
installed Noto Sans CJK KR source fonts.

This concatenates per-category exact results and recreates the English report
and all five figure families in PNG and SVG. It reads only saved summaries and
histograms, and verifies their accounting identities. It prominently labels
partial runs. The report and manifest identify the actual completed count.

After the full Slurm job has finished, record its final scheduler measurements
and independently audit every saved result:

```bash
.venv/bin/python src/finalize.py --root "$PWD"
```

This refuses an incomplete census or a concurrent runner, saves `sacct` evidence,
adds measured scheduler peak RSS to the manifest, regenerates the report, runs
the independent saved-result audit, and adds that audit outcome to the report.
The census timer and the postprocessing scope are recorded separately. The
production storage value is a byte snapshot before final report/audit generation.

To rerun only the independent audit, use:

```bash
.venv/bin/python src/audit_results.py --root "$PWD"
```

On a local results copy without the large raw files, use `python3
src/audit_results.py --root "$PWD" --results-only`. This stdlib-only audit checks
all saved histogram support, accounting identities, weighted exact medians,
capacity formulas, source metadata, output hashes and aggregate CSV equality.
It does not reprocess the original interaction rows. Its evidence is saved in
`evidence/final_results_audit.json`.

## Sources and deterministic preprocessing

The [official 0-core before-splitting table](https://amazon-reviews-2023.github.io/data_processing/0core.html)
lists 34 names; Unknown is excluded, leaving 33. The downloaded HTML snapshot
and extracted category list are in `evidence/`. Scheduling from small to large
uses only the official approximate sizes; all reported values are exact
counts from the complete files.

The sources are the official deduplicated 0-core rating-only `.csv.gz` files.
The alternative official Hugging Face CSV URL template is recorded in config.
The manifest records each actual URL, response metadata, file size and SHA-256
of the downloaded compressed file. Required columns are `user_id`,
`parent_asin`, and `timestamp`; `rating` is never filtered.

1. For each user-item pair, keep the minimum timestamp.
2. Sort each user's unique pairs by timestamp ascending, then binary lexical
   item ID ascending when timestamps tie.
3. Exclude users with one or two unique items. For each remaining user, assign
   the last item to test, penultimate item to validation, and all earlier items
   to training. Training-history length `h` is the number of training items.
4. Define the candidate catalog as the union of all training items in that
   category. A target outside it is cold. Each retained user supplies exactly
   one validation and one test record. No item-frequency/core filter applies.

The catalog is shared across that category's users. It is the specified
leave-last-two-out catalog, not a global-calendar cutoff. Category user/item
totals overlap across categories and must not be interpreted as globally unique.

## Output data dictionary

- `category_summary.csv`: exact original users/items/rows, deduplicated rows,
  removed duplicate records and users, users with one/two unique items,
  retained users, split counts, training catalog size, validation/test cold
  counts and ratios, singleton and at-most-five training-item ratios, exact
  mean/median training-item degree, maximum observed training history.
- `user_history_histogram.csv`: `category,train_history_length,user_count`,
  one row per **observed** positive `h`. An absent `h` has zero users. No tail
  truncation or evaluation-population decision is applied.
- `evaluation_capacity.csv`: one row per observed `h`; user count, warm
  validation/test/both counts; candidate minima/maxima/means/sums; users with
  at least ten candidates, including warm-target users with ten candidates.
  These are descriptive counts and never category pass/fail decisions.
- `item_degree_histogram.csv`: `category,degree,item_count`, the complete
  observed positive-degree histogram of the **training** catalog. Missing
  degrees have zero items. Original all-review degree is not mixed in.
- `resource_usage.csv`: actual category status, download/processing/total
  seconds, maximum worker RSS in KiB, compressed source bytes and errors.
- `manifest.json`: category status, source and output hashes, policy/config
  fingerprints, full execution environment, Slurm allocation, runtime/storage.
- `categories/NAME/`: exact per-category CSVs, `summary.json`,
  `validation.json`, `invalid_rows.json`, `resource_usage.json`.
- `figures/`: sparsity comparison, catalog/interaction scale, complete-history
  and item-degree survival distributions, and the requested sparsity/catalog
  scatter. Each scatter point is one category; the numbered legend lists all
  category names. Survival plots use every saved histogram bin.
- `report.md`: English analysis of observed full-data counts and distributions.
- `evidence/` and `logs/`: official list, synthetic/independent verification,
  environment, Slurm job details and per-category execution logs.

All ratio CSV fields use **fractions in [0,1]**, not percent units. Cold-target
ratios use retained users as denominator. Training-item ratios use training
catalog items. Median uses the mean of the two middle degrees for an even
catalog size. Undefined ratios for an empty population are empty/null.

For catalog size `C`, validation candidates after seen-item exclusion equal
`C-h`. Test candidates equal `C-h-1` when the validation item is in the catalog,
and `C-h` otherwise. This intersection matters for cold validation targets.
All training items are in the catalog and deduplication ensures that the
user's training/validation/test items are distinct. Warm targets remain in
the available candidate pool. No target is artificially inserted.

## Validation

Synthetic tests use a separate pure-Python oracle and include repeated pairs,
out-of-order rows, timestamp ties, exact even/odd medians, cold targets, zero
retained users, long histories, candidate pools below ten, malformed inputs,
and eight randomized datasets. Runner tests verify source integrity, resume
fingerprints, interruption accounting, relocated paths and actual worker
resource recording. The production batch runs these before full-data work.

Every full category also verifies both histogram sums and weighted sums,
one validation/test item per retained user, split cardinalities, no repeated
user-item pair across or within splits, deterministic order of **every**
consecutive retained record, candidate counts, and complete user/interaction
partitions. These are full-data checks, not sampled checks.
