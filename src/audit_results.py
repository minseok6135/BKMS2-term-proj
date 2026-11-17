#!/usr/bin/env python3
"""Independently audit all saved census results without rereading source rows.

Run after the complete 33-category census and report regeneration. Source files
are checked for presence and byte size; their recorded SHA-256 digests were
computed during download and verified on resume. Small result files are hashed
again. ``--results-only`` permits absent raw files in a copied results package.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import csv
import datetime as dt
import hashlib
import json
import math
from pathlib import Path
import re
import time


ARTIFACTS = {
    "summary.json", "evaluation_capacity.csv", "user_history_histogram.csv",
    "item_degree_histogram.csv", "validation.json", "invalid_rows.json",
}
CAPACITY_FIELDS = {
    "category", "train_history_length", "user_count", "validation_warm_users",
    "test_warm_users", "both_warm_users", "validation_candidates_min",
    "validation_candidates_max", "validation_candidates_mean",
    "validation_candidates_sum", "test_candidates_min", "test_candidates_max",
    "test_candidates_mean", "test_candidates_sum", "validation_candidates_ge10_users",
    "test_candidates_ge10_users", "validation_warm_candidates_ge10_users",
    "test_warm_candidates_ge10_users",
}
WORKER_CHECKS = {
    "retained_interactions", "item_histogram_item_count_sum",
    "item_histogram_weighted_interaction_sum", "user_histogram_user_count_sum",
    "user_histogram_weighted_interaction_sum", "validation_records", "test_records",
    "users_with_invalid_split_cardinality", "user_items_repeated_across_or_within_splits",
    "chronological_or_lexical_order_violations", "invalid_candidate_counts",
    "raw_user_partition", "deduplicated_partition",
}
SUMMARY_COUNTS = {
    "raw_users", "raw_items", "raw_interactions", "deduplicated_interactions",
    "duplicate_records_removed", "users_with_one_item", "users_with_two_items",
    "excluded_users", "retained_users", "train_interactions", "validation_interactions",
    "test_interactions", "train_items", "validation_cold_targets", "test_cold_targets",
    "max_train_history",
}


def _json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _csv(path):
    with Path(path).open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle, strict=True)
        fields = reader.fieldnames
        if not fields or len(fields) != len(set(fields)):
            raise ValueError(f"Missing or duplicate CSV header: {path}")
        rows = list(reader)
    if any(None in row or any(value is None for value in row.values()) for row in rows):
        raise ValueError(f"Malformed CSV row in {path}")
    return fields, rows


def _int(value):
    if isinstance(value, bool):
        raise ValueError("Boolean is not a census count")
    if isinstance(value, int):
        return value
    if isinstance(value, str) and re.fullmatch(r"-?[0-9]+", value):
        return int(value)
    raise ValueError(f"Not an exact integer: {value!r}")


def _matches(actual, expected):
    if expected is None:
        return actual is None or actual == ""
    if isinstance(expected, bool):
        return actual is expected
    if isinstance(expected, int):
        try:
            return _int(actual) == expected
        except ValueError:
            return False
    if isinstance(expected, float):
        try:
            value = float(actual)
            return math.isfinite(value) and math.isclose(value, expected, rel_tol=1e-12, abs_tol=1e-12)
        except (TypeError, ValueError):
            return False
    return actual == expected


def _brief(value):
    """Keep failure records bounded and valid even for NaN or huge histograms."""
    if isinstance(value, float) and not math.isfinite(value):
        return repr(value)
    if len(repr(value)) > 3000:
        return repr(value)[:3000] + " ..."
    return value


def _median(histogram, items):
    if not items:
        return None
    ranks = [(items - 1) // 2, items // 2]  # Zero-based ranks, including even catalogs.
    cumulative, values = 0, []
    for degree, count in sorted(histogram.items()):
        end = cumulative + count
        values.extend(degree for rank in ranks if cumulative <= rank < end)
        cumulative = end
    if len(values) != 2:
        raise ValueError("Degree histogram does not contain both median positions")
    return (values[0] + values[1]) / 2


class _Checks:
    def __init__(self):
        self.count = 0
        self.passed = 0
        self.failures = []

    def check(self, name, actual, expected=True):
        self.count += 1
        passed = _matches(actual, expected)
        if passed:
            self.passed += 1
        else:
            self.failures.append({"check": name, "actual": _brief(actual), "expected": _brief(expected)})
        return passed


def _category(root, name, entry, cfg, checks, results_only):
    prefix = name + "."
    before, failed_before = checks.count, len(checks.failures)
    out = root / "categories" / name
    checks.check(prefix + "manifest_status", entry.get("status"), "completed")
    digests = entry.get("output_sha256", {})
    checks.check(prefix + "manifest_output_names", sorted(digests), sorted(ARTIFACTS))
    for filename in sorted(ARTIFACTS):
        checks.check(prefix + "sha256." + filename, _sha256(out / filename), digests.get(filename))
    summary = _json(out / "summary.json")
    checks.check(prefix + "summary_category", summary.get("category"), name)
    for key in SUMMARY_COUNTS:
        checks.check(prefix + "nonnegative_integer." + key, _int(summary[key]) >= 0)
    counts = {key: _int(summary[key]) for key in SUMMARY_COUNTS}
    validation = _json(out / "validation.json")
    checks.check(prefix + "whole_category_validation", validation.get("all_checks_passed"))
    checks.check(prefix + "validation_covers_entire_source", validation.get("checks_cover_entire_category"))
    checks.check(prefix + "validation_category", validation.get("category"), name)
    worker_checks = validation.get("checks", {})
    checks.check(prefix + "required_worker_checks", WORKER_CHECKS <= set(worker_checks))
    for key, value in worker_checks.items():
        checks.check(prefix + "worker_check_passed." + key, value.get("passed"))
        checks.check(prefix + "worker_check_values." + key, value.get("actual"), value.get("expected"))
    invalid = _json(out / "invalid_rows.json")
    checks.check(prefix + "invalid_source_rows", invalid.get("invalid_rows"), 0)
    checks.check(prefix + "parsed_source_rows", invalid.get("parsed_rows"), counts["raw_interactions"])
    checks.check(prefix + "invalid_rows_category", invalid.get("category"), name)
    if "invalid_rows" in summary:
        checks.check(prefix + "summary_invalid_rows", summary["invalid_rows"], 0)

    source = entry["source"]
    checks.check(prefix + "source_digest_format", bool(re.fullmatch(r"[a-f0-9]{64}", source.get("sha256", ""))))
    checks.check(prefix + "source_url", source.get("url"), cfg["source"]["gzip_url_template"].format(category=name))
    source_path = root / "raw" / (name + ".csv.gz")
    source_present = source_path.is_file()
    if source_present:
        checks.check(prefix + "source_size_bytes", source_path.stat().st_size, _int(source["size_bytes"]))
    else:
        checks.check(prefix + "source_present_or_results_only", results_only)

    h_fields, h_rows = _csv(out / "user_history_histogram.csv")
    d_fields, d_rows = _csv(out / "item_degree_histogram.csv")
    e_fields, e_rows = _csv(out / "evaluation_capacity.csv")
    checks.check(prefix + "history_schema", sorted(h_fields), ["category", "train_history_length", "user_count"])
    checks.check(prefix + "degree_schema", sorted(d_fields), ["category", "degree", "item_count"])
    checks.check(prefix + "capacity_schema_no_selection_columns", sorted(e_fields), sorted(CAPACITY_FIELDS))
    for filename, rows in [("history", h_rows), ("degree", d_rows), ("capacity", e_rows)]:
        checks.check(prefix + filename + "_row_categories", all(row["category"] == name for row in rows))
    history = {_int(row["train_history_length"]): _int(row["user_count"]) for row in h_rows}
    degree = {_int(row["degree"]): _int(row["item_count"]) for row in d_rows}
    checks.check(prefix + "history_no_duplicate_bins", len(history), len(h_rows))
    checks.check(prefix + "degree_no_duplicate_bins", len(degree), len(d_rows))
    checks.check(prefix + "history_positive_support_and_counts", all(h >= 1 and n >= 1 for h, n in history.items()))
    checks.check(prefix + "degree_positive_support_and_counts", all(d >= 1 and n >= 1 for d, n in degree.items()))
    checks.check(prefix + "history_sorted", [_int(r["train_history_length"]) for r in h_rows], sorted(history))
    checks.check(prefix + "degree_sorted", [_int(r["degree"]) for r in d_rows], sorted(degree))

    users, train, catalog = sum(history.values()), sum(h*n for h, n in history.items()), sum(degree.values())
    weighted_degree = sum(d*n for d, n in degree.items())
    checks.check(prefix + "history_user_sum", users, counts["retained_users"])
    checks.check(prefix + "history_weighted_sum", train, counts["train_interactions"])
    checks.check(prefix + "degree_item_sum", catalog, counts["train_items"])
    checks.check(prefix + "degree_weighted_sum", weighted_degree, counts["train_interactions"])
    checks.check(prefix + "maximum_history", max(history, default=0), counts["max_train_history"])
    checks.check(prefix + "validation_one_per_user", counts["validation_interactions"], users)
    checks.check(prefix + "test_one_per_user", counts["test_interactions"], users)
    checks.check(prefix + "raw_pair_accounting", counts["raw_interactions"], counts["deduplicated_interactions"] + counts["duplicate_records_removed"])
    checks.check(prefix + "excluded_user_accounting", counts["excluded_users"], counts["users_with_one_item"] + counts["users_with_two_items"])
    checks.check(prefix + "raw_user_accounting", counts["raw_users"], counts["excluded_users"] + users)
    checks.check(prefix + "deduplicated_accounting", counts["deduplicated_interactions"], counts["users_with_one_item"] + 2*counts["users_with_two_items"] + train + 2*users)
    checks.check(prefix + "raw_item_count_bounds", catalog <= counts["raw_items"] <= counts["deduplicated_interactions"])
    checks.check(prefix + "raw_user_count_bounds", counts["raw_users"] <= counts["raw_interactions"])
    checks.check(prefix + "degree_one_ratio", summary["item_degree_one_ratio"], degree.get(1, 0)/catalog if catalog else None)
    checks.check(prefix + "degree_le5_ratio", summary["item_degree_le5_ratio"], sum(n for d, n in degree.items() if d <= 5)/catalog if catalog else None)
    checks.check(prefix + "degree_mean", summary["item_degree_mean"], weighted_degree/catalog if catalog else None)
    checks.check(prefix + "degree_exact_weighted_median", summary["item_degree_median"], _median(degree, catalog))

    e_support = [_int(row["train_history_length"]) for row in e_rows]
    checks.check(prefix + "capacity_entire_history_support", e_support, sorted(history))
    total_val_warm = total_test_warm = 0
    for row in e_rows:
        h, n = _int(row["train_history_length"]), _int(row["user_count"])
        hp = prefix + f"h{h}."
        checks.check(hp + "user_count", n, history[h])
        v, t, both = (_int(row[k]) for k in ("validation_warm_users", "test_warm_users", "both_warm_users"))
        checks.check(hp + "warm_marginal_bounds", 0 <= v <= n and 0 <= t <= n)
        checks.check(hp + "warm_joint_bounds", max(0, v+t-n) <= both <= min(v, t))
        base = catalog - h
        val_ge10 = n if base >= 10 else 0
        test_ge10 = n if base >= 11 else n-v if base == 10 else 0
        test_warm_ge10 = t if base >= 11 else t-both if base == 10 else 0
        expected = {
            "validation_candidates_min": base, "validation_candidates_max": base,
            "validation_candidates_mean": float(base), "validation_candidates_sum": base*n,
            "test_candidates_min": base-int(v > 0), "test_candidates_max": base-int(v == n),
            "test_candidates_mean": (base*n-v)/n, "test_candidates_sum": base*n-v,
            "validation_candidates_ge10_users": val_ge10, "test_candidates_ge10_users": test_ge10,
            "validation_warm_candidates_ge10_users": v if base >= 10 else 0,
            "test_warm_candidates_ge10_users": test_warm_ge10,
        }
        checks.check(hp + "candidate_nonnegative", base >= 0 and base-int(v > 0) >= 0)
        for key, value in expected.items():
            checks.check(hp + key, row[key], value)
        total_val_warm += v
        total_test_warm += t
    checks.check(prefix + "validation_cold_count", counts["validation_cold_targets"], users-total_val_warm)
    checks.check(prefix + "test_cold_count", counts["test_cold_targets"], users-total_test_warm)
    checks.check(prefix + "validation_cold_ratio", summary["validation_cold_target_ratio"], (users-total_val_warm)/users if users else None)
    checks.check(prefix + "test_cold_ratio", summary["test_cold_target_ratio"], (users-total_test_warm)/users if users else None)
    for key in ("validation_cold_target_ratio", "test_cold_target_ratio", "item_degree_one_ratio", "item_degree_le5_ratio"):
        checks.check(prefix + key + "_unit_interval", summary[key] is None or 0 <= float(summary[key]) <= 1)
    record = {
        "category": name, "status": "passed" if len(checks.failures) == failed_before else "failed",
        "checks_run": checks.count-before, "checks_failed": len(checks.failures)-failed_before,
        "source_file_present": source_present, "source_size_bytes": source["size_bytes"],
        "retained_users": users, "train_items": catalog, "train_interactions": train,
        "history_bins": len(history), "degree_bins": len(degree),
    }
    return record, summary, {"evaluation_capacity.csv": e_rows, "user_history_histogram.csv": h_rows,
                             "item_degree_histogram.csv": d_rows}


def audit(root, results_only=False):
    """Audit the full saved census; always save an evidence JSON and return it."""
    root = Path(root).resolve()
    started = time.perf_counter()
    checks = _Checks()
    categories = []
    evidence = {
        "schema_version": 1, "root": str(root), "results_only": bool(results_only),
        "started_at": dt.datetime.now(dt.timezone.utc).isoformat(),
        "method": "Independent stdlib audit of saved results: complete histogram support, exact integer accounting, weighted median, warm/cold and candidate formulas, output SHA-256 and aggregate CSV equality.",
        "source_verification": "Raw sources are not rescanned. Present source file byte sizes are checked against manifests; SHA-256 digests were computed during download and checked on pipeline resume.",
        "ratio_absolute_tolerance": 1e-12, "numeric_relative_tolerance": 1e-12,
        "categories": categories,
    }
    try:
        cfg, manifest = _json(root / "config.json"), _json(root / "manifest.json")
        official = _json(root / "evidence" / "official_categories.json")
        targets = cfg["categories"]
        official_targets = official["target_categories"]
        checks.check("configured_category_count", len(targets), 33)
        checks.check("configured_unique_category_count", len(set(targets)), 33)
        checks.check("official_target_category_count", len(official_targets), 33)
        checks.check("official_unique_target_category_count", len(set(official_targets)), 33)
        checks.check("configured_categories_match_official", sorted(targets), sorted(official_targets))
        checks.check("official_targets_exclude_unknown", "Unknown" not in official_targets)
        checks.check("configured_targets_exclude_unknown", "Unknown" not in targets)
        checks.check("official_named_categories_match_target_set", sorted(set(official["official_categories"])-{"Unknown"}), sorted(official_targets))
        checks.check("manifest_category_set", sorted(manifest["categories"]), sorted(targets))
        checks.check("all_categories_marked_completed", all(entry.get("status") == "completed" for entry in manifest["categories"].values()))
        checks.check("manifest_all_completed", manifest.get("all_completed"))
        checks.check("configuration_sha256", _sha256(root / "config.json"), manifest["config_sha256"])
        checks.check("preprocessing_worker_sha256", _sha256(root / "src" / "worker.py"), manifest["worker_sha256"])
        summaries, saved_rows = {}, {}
        for name in targets:
            try:
                record, summary, rows = _category(root, name, manifest["categories"][name], cfg, checks, results_only)
                categories.append(record)
                summaries[name], saved_rows[name] = summary, rows
            except Exception as exc:
                checks.check(name + ".readable_complete_category_artifacts", str(exc), "all artifacts readable and consistent")
                categories.append({"category": name, "status": "failed", "error": str(exc)})
        checks.check("independently_audited_category_count", len(summaries), 33)
        fields, aggregate_summary = _csv(root / "category_summary.csv")
        checks.check("aggregate_summary_category_count", len(aggregate_summary), 33)
        checks.check("aggregate_summary_category_set", sorted(row["category"] for row in aggregate_summary), sorted(targets))
        for row in aggregate_summary:
            name = row["category"]
            summary = summaries[name]
            checks.check(name + ".aggregate_summary_all_fields", set(summary) <= set(fields))
            for key, expected in summary.items():
                checks.check(name + ".aggregate_summary." + key, row.get(key), expected)
        for filename, index_key in [("evaluation_capacity.csv", "train_history_length"),
                                    ("user_history_histogram.csv", "train_history_length"),
                                    ("item_degree_histogram.csv", "degree")]:
            aggregate_fields, aggregate = _csv(root / filename)
            if filename == "evaluation_capacity.csv":
                checks.check("aggregate_capacity_schema_no_selection_columns", sorted(aggregate_fields), sorted(CAPACITY_FIELDS))
            by_category = defaultdict(list)
            for row in aggregate:
                by_category[row["category"]].append(row)
            checks.check(filename + ".no_unconfigured_categories", set(by_category) <= set(targets))
            for name, rows in saved_rows.items():
                actual = sorted(by_category[name], key=lambda row: _int(row[index_key]))
                expected = sorted(rows[filename], key=lambda row: _int(row[index_key]))
                checks.check(name + ".aggregate_identical." + filename, actual, expected)
        _, usage_rows = _csv(root / "resource_usage.csv")
        checks.check("resource_usage_category_count", len(usage_rows), 33)
        checks.check("resource_usage_category_set", sorted(row["category"] for row in usage_rows), sorted(targets))
        for row in usage_rows:
            name, entry = row["category"], manifest["categories"][row["category"]]
            checks.check(name + ".resource_status", row["status"], "completed")
            for key in ("download_seconds", "processing_seconds", "total_seconds", "max_rss_kib"):
                checks.check(name + ".resource_manifest." + key, row[key], entry[key])
                checks.check(name + ".resource_positive." + key, float(row[key]) > 0)
            checks.check(name + ".resource_source_bytes", row["source_bytes"], _int(entry["source"]["size_bytes"]))
            checks.check(name + ".resource_no_error", row["error"], "")
        evidence["manifest_sha256"] = _sha256(root / "manifest.json")
        evidence["audit_code_sha256"] = _sha256(__file__)
    except Exception as exc:
        checks.check("readable_complete_final_result_package", str(exc), "all required final results present")
    evidence.update({
        "status": "passed" if not checks.failures else "failed", "checks_run": checks.count,
        "checks_passed": checks.passed, "checks_failed": len(checks.failures),
        "failures": checks.failures, "elapsed_seconds": time.perf_counter()-started,
        "finished_at": dt.datetime.now(dt.timezone.utc).isoformat(),
    })
    path = root / "evidence" / "final_results_audit.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(evidence, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)
    return evidence


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--results-only", action="store_true", help="Permit missing raw source files in a copied results package")
    args = parser.parse_args()
    result = audit(args.root, args.results_only)
    print(json.dumps({key: result[key] for key in ("status", "checks_run", "checks_passed", "checks_failed", "elapsed_seconds")}, indent=2))
    if result["failures"]:
        print(json.dumps(result["failures"][:10], indent=2, ensure_ascii=False))
    return 0 if result["status"] == "passed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
