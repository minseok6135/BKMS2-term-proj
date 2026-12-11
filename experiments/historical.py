"""Reproduce the category census, pilot study, and comparison with archived Exact results."""
import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from exact import reconstruct
from pipeline import compile_trainer, lock, train_model
from report_results import filtered, load_panel, read_csv, target_hits, write_csv
from search import CATEGORIES, K, SEEDS, dump, sha256
from split import prepare

HERE = Path(__file__).resolve().parent
CENSUS_SQL = """
    WITH pairs AS (
        SELECT user_id, parent_asin, min(timestamp::BIGINT) AS first_review
        FROM read_csv(?, header=true, all_varchar=true)
        GROUP BY user_id,parent_asin
    ), ordered AS (
        SELECT user_id, parent_asin,
               row_number() OVER (PARTITION BY user_id ORDER BY first_review DESC,parent_asin DESC) AS from_end
        FROM pairs
    ), training AS MATERIALIZED (
        SELECT user_id,parent_asin FROM ordered WHERE from_end > 2
    ), degrees AS (
        SELECT parent_asin, count(*) AS degree FROM training GROUP BY parent_asin
    )
    SELECT count(*), count(*) FILTER (WHERE degree <= 5), sum(degree),
           (SELECT count(DISTINCT user_id) FROM training)
    FROM degrees
"""


def count_census(raw, scratch):
    import duckdb
    # A file-backed connection keeps the database and temporary spill files in WORK.
    with TemporaryDirectory(dir=scratch) as temp, duckdb.connect(str(Path(temp) / "census.db")) as db:
        db.execute("SET threads=6")
        db.execute("SET memory_limit='20GB'")
        counts = db.execute(CENSUS_SQL, [str(raw)]).fetchone()
    items, rare, interactions, users = map(int, counts)
    if min(items, interactions, users) <= 0 or not 0 <= rare <= items:
        raise ValueError(f"No valid training catalog for category selection: {raw}")
    return dict(train_items=items, item_degree_le5_ratio=rare / items,
                mean_train_history=interactions / users)


def census(raw_dir, work, out):
    sources = json.loads((HERE / "historical_sources.json").read_text())
    cache = work / "selection_census"
    rows = []
    with lock(cache):
        for category, source in sources.items():
            raw = raw_dir / (category + ".csv.gz")
            if raw.stat().st_size != source["size_bytes"] or sha256(raw) != source["sha256"]:
                raise ValueError(f"Source data verification failed for category selection: {raw}")
            checkpoint = cache / (category + ".json")
            fingerprint = {"source": source["sha256"], "code": sha256(Path(__file__))}
            record = json.loads(checkpoint.read_text()) if checkpoint.is_file() else {}
            if record.get("fingerprint") != fingerprint:
                row = {"category": category, **count_census(raw, cache)}
                record = {"fingerprint": fingerprint, "row": row}
                dump(checkpoint, record)
            rows.append(record["row"])
    write_csv(out / "selection_census.csv", rows)


def exact_metrics(work, category, history_policy):
    folder = work / category
    split_path = folder / "split.json"
    split = json.loads(split_path.read_text())
    if split["category"] != category or split["history_policy"] != history_policy:
        raise ValueError(f"These Exact results use a different split: {folder}")
    nval, lengths, seen, targets, _ = load_panel(folder, split)
    user_index = np.repeat(np.arange(len(lengths)), lengths)
    metrics = {}
    for seed in SEEDS:
        case = folder / str(seed)
        record = json.loads((case / "evaluation.json").read_text())
        rankings = case / "rankings.npz"
        if (record["category"] != category or record["seed"] != seed
                or record["split_sha256"] != sha256(split_path)
                or record["cohort_sha256"] != split["split_sha256"]["cohort.npz"]
                or record["rankings_sha256"] != sha256(rankings)):
            raise ValueError(f"Failed to match the archived Exact results to the evaluation split: {case}")
        with np.load(rankings, allow_pickle=False) as arr:
            exact = arr["exact"][nval:]
        filtered(exact, seen, split["train_items"])
        hits = target_hits(exact, targets, user_index)
        per_user = np.bincount(user_index[hits], minlength=len(lengths))
        precision, recall = per_user / K, per_user / lengths
        if history_policy == "five":
            # The original pilot's summarizer reduced both columns in this order.
            p_mean, r_mean = np.column_stack((precision, recall)).mean(axis=0)
        else:
            p_mean, r_mean = precision.mean(), recall.mean()
        metrics[seed] = dict(hits=int(per_user.sum()), precision=float(p_mean), macro_recall=float(r_mean))
    return metrics


def pilot(raw_dir, work, out, trainer=None):
    pilot_work = work / "pilot"
    if trainer is None:
        trainer = work / "bin/train"
        if not trainer.is_file():
            with lock(work):
                compile_trainer(work, "g++")
    trainer = trainer.resolve()
    rows = []
    with lock(pilot_work):
        for category in CATEGORIES:
            prepare(category, raw_dir, pilot_work, history_policy="five")
            for seed in SEEDS:
                train_model(pilot_work / category, seed, trainer)
                reconstruct(category, seed, pilot_work)
            by_seed = exact_metrics(pilot_work, category, "five")
            rows.append(dict(category=category, recall=float(np.mean([r["macro_recall"] for r in by_seed.values()]))))
    write_csv(out / "pilot_exact.csv", rows)


def reconcile(work, out, archive):
    original = read_csv(archive)
    references = {(r["category"], int(r["seed"])): r for r in original}
    if len(original) != len(references) or set(references) != {(c,s) for c in CATEGORIES for s in SEEDS}:
        raise ValueError("Expected archived Exact measurements for all four categories and three seeds.")
    rows = []
    for category in CATEGORIES:
        for seed, metrics in exact_metrics(work, category, "all").items():
            row = dict(category=category, seed=seed)
            for key, value in metrics.items():
                row["archived_" + key] = references[category, seed]["archived_" + key]
                row["observed_" + key] = value
            rows.append(row)
    write_csv(out / "baseline_reconciliation.csv", rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("census", "pilot", "reconcile"))
    parser.add_argument("--raw-dir", type=Path, help="Directory containing the official <category>.csv.gz files")
    parser.add_argument("--work", required=True, type=Path, help="Directory containing the main experiment splits and training artifacts")
    parser.add_argument("--out", required=True, type=Path, help="Output directory for the census, pilot, and Exact comparison tables")
    parser.add_argument("--trainer", type=Path, help="Existing Adam C++ trainer for the pilot experiments")
    parser.add_argument("--archive", type=Path, default=HERE.parent / "data/baseline_reconciliation.csv",
                        help="12-row CSV containing the archived Exact measurements (archived_* columns)")
    args = parser.parse_args()
    if args.stage in ("census", "pilot") and args.raw_dir is None:
        parser.error("The census and pilot stages require --raw-dir.")
    if args.stage == "census":
        census(args.raw_dir, args.work, args.out)
    elif args.stage == "pilot":
        pilot(args.raw_dir, args.work, args.out, args.trainer)
    else:
        reconcile(args.work, args.out, args.archive)


if __name__ == "__main__":
    main()
