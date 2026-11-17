#!/usr/bin/env python3
"""Exact, disk-backed, single-category Amazon Reviews 2023 census.

The source CSV is parsed once. Subsequent exact aggregations use a temporary
DuckDB database. No rating, item-frequency, history-length, or sampling filter
is applied. A malformed or invalid source fails the category explicitly.
"""

from __future__ import annotations

import argparse
import csv
import gzip
import json
import os
from pathlib import Path
import resource
import shutil
import time
import traceback

import duckdb


REQUIRED_COLUMNS = ("user_id", "parent_asin", "timestamp")


def _json(path: Path, value: object) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
    temporary.replace(path)


def _sql_string(value: object) -> str:
    return "'" + str(value).replace("'", "''") + "'"


def _header(source: Path) -> list[str]:
    opener = gzip.open if source.name.endswith(".gz") else open
    with opener(source, "rt", encoding="utf-8-sig", newline="") as handle:
        try:
            columns = next(csv.reader(handle, strict=True))
        except (StopIteration, csv.Error) as exc:
            raise ValueError(f"Missing or malformed CSV header: {exc}") from exc
    missing = sorted(set(REQUIRED_COLUMNS) - set(columns))
    if missing:
        raise ValueError(f"Missing required columns: {missing}; found {columns}")
    if len(columns) != len(set(columns)):
        raise ValueError(f"Duplicate CSV column names: {columns}")
    return columns


def _copy_csv(connection: duckdb.DuckDBPyConnection, query: str, path: Path) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    connection.execute(f"COPY ({query}) TO {_sql_string(temporary)} (HEADER, DELIMITER ',')")
    temporary.replace(path)


def _exact_median(histogram: list[tuple[int, int]], count: int) -> float | None:
    if not count:
        return None
    first_rank, second_rank = (count + 1) // 2, (count + 2) // 2
    cumulative = 0
    first = second = None
    for degree, items in histogram:
        cumulative += items
        if first is None and cumulative >= first_rank:
            first = degree
        if cumulative >= second_rank:
            second = degree
            break
    if first is None or second is None:
        raise AssertionError("Item histogram does not contain both median ranks")
    return (first + second) / 2


def process_category(
    source: str | Path,
    output_dir: str | Path,
    category: str,
    memory_limit: str = "48GB",
    threads: int = 16,
    temp_dir: str | Path | None = None,
) -> dict:
    """Process the entire source; write auditable exact category artifacts.

    ``output_dir`` is this category's directory, not a common output parent.
    Linux ``resource.getrusage`` reports maximum resident memory in KiB. Use
    one fresh process per category to obtain independent peak RSS values.
    """
    started = time.monotonic()
    source, output = Path(source).resolve(), Path(output_dir).resolve()
    output.mkdir(parents=True, exist_ok=True)
    if int(threads) < 1:
        raise ValueError("threads must be positive")
    scratch_parent = Path(temp_dir).resolve() if temp_dir else output
    scratch = scratch_parent / f"duckdb_spill_{category}_{os.getpid()}"
    scratch.mkdir(parents=True, exist_ok=True)
    database = output / "working.duckdb"
    # Only replace this worker's own incomplete intermediates on a retry.
    for old in (database, Path(str(database) + ".wal")):
        if old.exists():
            old.unlink()
    for filename in ("summary.json", "validation.json", "resource_usage.json"):
        (output / filename).unlink(missing_ok=True)
    connection = None
    success = False
    stage = "header"
    validation: dict = {"category": category, "status": "running", "checks": {}}
    try:
        columns = _header(source)
        connection = duckdb.connect(str(database))
        connection.execute(f"SET memory_limit={_sql_string(memory_limit)}")
        connection.execute(f"SET threads={int(threads)}")
        connection.execute(f"SET temp_directory={_sql_string(scratch)}")
        connection.execute("SET preserve_insertion_order=false")
        stage = "parse_source"
        # all_varchar prevents inference from silently coercing IDs or timestamps.
        # Explicit columns preserve header spelling and disable CSV type inference.
        column_sql = "{" + ",".join(f"{_sql_string(name)}:'VARCHAR'" for name in columns) + "}"
        connection.execute(
            "CREATE TABLE raw AS SELECT user_id, parent_asin, timestamp "
            f"FROM read_csv({_sql_string(source)}, header=true, delim=',', "
            f"columns={column_sql}, strict_mode=true, ignore_errors=false, "
            "null_padding=false, parallel=true)"
        )
        stage = "validate_source"
        invalid_predicate = (
            "user_id IS NULL OR length(trim(user_id))=0 OR "
            "parent_asin IS NULL OR length(trim(parent_asin))=0 OR "
            "timestamp IS NULL OR NOT regexp_full_match(timestamp, '[+-]?[0-9]+') OR "
            "try_cast(timestamp AS BIGINT) IS NULL"
        )
        counts = connection.execute(
            "SELECT count(*), "
            "count(*) FILTER (WHERE user_id IS NULL OR length(trim(user_id))=0), "
            "count(*) FILTER (WHERE parent_asin IS NULL OR length(trim(parent_asin))=0), "
            "count(*) FILTER (WHERE timestamp IS NULL OR "
            "NOT regexp_full_match(timestamp, '[+-]?[0-9]+') OR "
            "try_cast(timestamp AS BIGINT) IS NULL), "
            f"count(*) FILTER (WHERE {invalid_predicate}) FROM raw"
        ).fetchone()
        invalid = {
            "category": category,
            "status": "failed" if counts[4] else "valid",
            "parsed_rows": counts[0],
            "invalid_rows": counts[4],
            "missing_or_blank_user_id": counts[1],
            "missing_or_blank_parent_asin": counts[2],
            "invalid_integer_timestamp": counts[3],
            "handling": "Fail category; no invalid row is silently omitted.",
            "examples": [],
        }
        if counts[4]:
            invalid["examples"] = [
                dict(zip(REQUIRED_COLUMNS, row))
                for row in connection.execute(
                    f"SELECT user_id,parent_asin,timestamp FROM raw WHERE {invalid_predicate} LIMIT 20"
                ).fetchall()
            ]
        _json(output / "invalid_rows.json", invalid)
        if counts[4]:
            raise ValueError(f"{counts[4]} invalid source rows; see {output / 'invalid_rows.json'}")

        stage = "deduplicate"
        connection.execute(
            "CREATE TABLE pairs AS SELECT user_id,parent_asin,"
            "min(cast(timestamp AS BIGINT)) AS timestamp "
            "FROM raw GROUP BY user_id,parent_asin"
        )
        connection.execute("DROP TABLE raw")
        connection.execute(
            "CREATE TABLE user_degrees AS SELECT user_id,count(*) AS n FROM pairs GROUP BY user_id"
        )
        user_stats = connection.execute(
            "SELECT count(*),count(*) FILTER (WHERE n=1),count(*) FILTER (WHERE n=2),"
            "count(*) FILTER (WHERE n>=3),coalesce(sum(n),0),"
            "coalesce(sum(n) FILTER (WHERE n>=3),0),coalesce(max(n-2) FILTER (WHERE n>=3),0) "
            "FROM user_degrees"
        ).fetchone()
        raw_items = connection.execute("SELECT count(DISTINCT parent_asin) FROM pairs").fetchone()[0]
        retained_users = user_stats[3]
        summary = {
            "category": category,
            "status": "complete",
            "raw_users": user_stats[0],
            "raw_items": raw_items,
            "raw_interactions": counts[0],
            "deduplicated_interactions": int(user_stats[4]),
            "duplicate_records_removed": counts[0] - int(user_stats[4]),
            "users_with_one_item": user_stats[1],
            "users_with_two_items": user_stats[2],
            "excluded_users": user_stats[1] + user_stats[2],
            "retained_users": retained_users,
            "max_train_history": user_stats[6],
            "invalid_rows": 0,
        }

        stage = "chronological_split"
        connection.execute(
            "CREATE TABLE ordered AS SELECT p.*,d.n,"
            "row_number() OVER (PARTITION BY p.user_id ORDER BY p.timestamp,p.parent_asin) AS seq "
            "FROM pairs p JOIN user_degrees d USING(user_id) WHERE d.n>=3"
        )
        connection.execute("DROP TABLE pairs")
        connection.execute("DROP TABLE user_degrees")
        connection.execute(
            "CREATE TABLE item_degrees AS SELECT parent_asin,count(*) AS degree "
            "FROM ordered WHERE seq<=n-2 GROUP BY parent_asin"
        )
        connection.execute(
            "CREATE TABLE item_histogram AS SELECT degree,count(*) AS item_count "
            "FROM item_degrees GROUP BY degree"
        )
        item_histogram = [tuple(map(int, row)) for row in connection.execute(
            "SELECT degree,item_count FROM item_histogram ORDER BY degree"
        ).fetchall()]
        train_items = sum(items for _, items in item_histogram)
        train_interactions = sum(degree * items for degree, items in item_histogram)
        summary.update({
            "train_items": train_items,
            "train_interactions": train_interactions,
            "validation_interactions": retained_users,
            "test_interactions": retained_users,
            "item_degree_one_ratio": (
                sum(items for degree, items in item_histogram if degree == 1) / train_items
                if train_items else None
            ),
            "item_degree_le5_ratio": (
                sum(items for degree, items in item_histogram if degree <= 5) / train_items
                if train_items else None
            ),
            "item_degree_mean": train_interactions / train_items if train_items else None,
            "item_degree_median": _exact_median(item_histogram, train_items),
        })

        stage = "evaluation_capacity"
        connection.execute(
            "CREATE TABLE targets AS SELECT user_id,max(n)-2 AS train_history_length,"
            "max(parent_asin) FILTER (WHERE seq=n-1) AS validation_item,"
            "max(parent_asin) FILTER (WHERE seq=n) AS test_item "
            "FROM ordered GROUP BY user_id"
        )
        connection.execute(
            "CREATE TABLE capacities AS SELECT t.*,"
            "(v.parent_asin IS NOT NULL)::INTEGER AS validation_warm,"
            "(q.parent_asin IS NOT NULL)::INTEGER AS test_warm,"
            f"{train_items}-t.train_history_length AS validation_candidates,"
            f"{train_items}-t.train_history_length-(v.parent_asin IS NOT NULL)::INTEGER AS test_candidates "
            "FROM targets t LEFT JOIN item_degrees v ON t.validation_item=v.parent_asin "
            "LEFT JOIN item_degrees q ON t.test_item=q.parent_asin"
        )
        target_stats = connection.execute(
            "SELECT coalesce(sum(1-validation_warm),0),coalesce(sum(1-test_warm),0) FROM capacities"
        ).fetchone()
        summary.update({
            "validation_cold_targets": int(target_stats[0]),
            "validation_cold_target_ratio": int(target_stats[0]) / retained_users if retained_users else None,
            "test_cold_targets": int(target_stats[1]),
            "test_cold_target_ratio": int(target_stats[1]) / retained_users if retained_users else None,
        })
        connection.execute(
            "CREATE TABLE user_histogram AS SELECT train_history_length,count(*) AS user_count "
            "FROM targets GROUP BY train_history_length"
        )
        category_sql = _sql_string(category)
        _copy_csv(connection,
            f"SELECT {category_sql} AS category,train_history_length,user_count "
            "FROM user_histogram ORDER BY train_history_length",
            output / "user_history_histogram.csv",
        )
        _copy_csv(connection,
            f"SELECT {category_sql} AS category,degree,item_count FROM item_histogram ORDER BY degree",
            output / "item_degree_histogram.csv",
        )
        _copy_csv(connection,
            f"SELECT {category_sql} AS category,train_history_length,count(*) AS user_count,"
            "sum(validation_warm)::BIGINT AS validation_warm_users,"
            "sum(test_warm)::BIGINT AS test_warm_users,"
            "sum(validation_warm*test_warm)::BIGINT AS both_warm_users,"
            "min(validation_candidates) AS validation_candidates_min,"
            "max(validation_candidates) AS validation_candidates_max,"
            "avg(validation_candidates) AS validation_candidates_mean,"
            "sum(validation_candidates)::BIGINT AS validation_candidates_sum,"
            "min(test_candidates) AS test_candidates_min,"
            "max(test_candidates) AS test_candidates_max,"
            "avg(test_candidates) AS test_candidates_mean,"
            "sum(test_candidates)::BIGINT AS test_candidates_sum,"
            "count(*) FILTER (WHERE validation_candidates>=10) AS validation_candidates_ge10_users,"
            "count(*) FILTER (WHERE test_candidates>=10) AS test_candidates_ge10_users,"
            "count(*) FILTER (WHERE validation_warm=1 AND validation_candidates>=10) "
            "AS validation_warm_candidates_ge10_users,"
            "count(*) FILTER (WHERE test_warm=1 AND test_candidates>=10) "
            "AS test_warm_candidates_ge10_users "
            "FROM capacities GROUP BY train_history_length ORDER BY train_history_length",
            output / "evaluation_capacity.csv",
        )

        stage = "verify_invariants"
        checks = validation["checks"]

        def check(name: str, actual: object, expected: object) -> None:
            checks[name] = {"passed": actual == expected, "actual": actual, "expected": expected}
            if actual != expected:
                raise AssertionError(f"{name}: actual {actual!r}, expected {expected!r}")

        actual_split = connection.execute(
            "SELECT count(*),count(*) FILTER (WHERE seq<=n-2),"
            "count(*) FILTER (WHERE seq=n-1),count(*) FILTER (WHERE seq=n) FROM ordered"
        ).fetchone()
        check("retained_interactions", actual_split[0], int(user_stats[5]))
        check("item_histogram_item_count_sum", train_items,
              connection.execute("SELECT count(*) FROM item_degrees").fetchone()[0])
        check("item_histogram_weighted_interaction_sum", train_interactions, actual_split[1])
        user_hist_stats = connection.execute(
            "SELECT coalesce(sum(user_count),0),coalesce(sum(train_history_length*user_count),0) "
            "FROM user_histogram"
        ).fetchone()
        check("user_histogram_user_count_sum", int(user_hist_stats[0]), retained_users)
        check("user_histogram_weighted_interaction_sum", int(user_hist_stats[1]), train_interactions)
        check("validation_records", actual_split[2], retained_users)
        check("test_records", actual_split[3], retained_users)
        bad_users = connection.execute(
            "SELECT count(*) FROM (SELECT user_id FROM ordered GROUP BY user_id "
            "HAVING count(*) FILTER (WHERE seq=n-1)<>1 "
            "OR count(*) FILTER (WHERE seq=n)<>1 "
            "OR count(*) FILTER (WHERE seq<=n-2)<>max(n)-2 "
            "OR count(*)<>max(n) OR min(seq)<>1 OR max(seq)<>max(n))"
        ).fetchone()[0]
        check("users_with_invalid_split_cardinality", bad_users, 0)
        overlapping = connection.execute(
            "SELECT count(*) FROM (SELECT user_id,parent_asin FROM ordered "
            "GROUP BY user_id,parent_asin HAVING count(*)<>1)"
        ).fetchone()[0]
        check("user_items_repeated_across_or_within_splits", overlapping, 0)
        # Verify every consecutive pair in the full retained data, including tied
        # timestamps. This is an exact check, not a sample of split boundaries.
        bad_order = connection.execute(
            "SELECT count(*) FROM (SELECT timestamp,parent_asin,"
            "lag(timestamp) OVER w AS previous_timestamp,lag(parent_asin) OVER w AS previous_item "
            "FROM ordered WINDOW w AS (PARTITION BY user_id ORDER BY seq)) "
            "WHERE timestamp<previous_timestamp OR "
            "(timestamp=previous_timestamp AND parent_asin<=previous_item)"
        ).fetchone()[0]
        check("chronological_or_lexical_order_violations", bad_order, 0)
        bad_capacity = connection.execute(
            "SELECT count(*) FROM capacities WHERE validation_candidates<0 OR test_candidates<0 "
            "OR validation_candidates-test_candidates<>validation_warm"
        ).fetchone()[0]
        check("invalid_candidate_counts", bad_capacity, 0)
        check("raw_user_partition", summary["raw_users"], summary["excluded_users"] + retained_users)
        check("deduplicated_partition", summary["deduplicated_interactions"],
              summary["users_with_one_item"] + 2 * summary["users_with_two_items"] +
              train_interactions + 2 * retained_users)
        validation.update({"status": "passed", "all_checks_passed": True,
                           "checks_cover_entire_category": True})
        _json(output / "validation.json", validation)
        success = True
    except Exception as exc:
        if stage in {"header", "parse_source"}:
            _json(output / "invalid_rows.json", {
                "category": category, "status": "failed", "stage": stage,
                "invalid_rows": None, "error_type": type(exc).__name__, "error": str(exc),
                "handling": "Strict parser aborted category; malformed row count unavailable; no result published.",
            })
        validation.update({"status": "failed", "all_checks_passed": False,
                           "stage": stage, "error_type": type(exc).__name__, "error": str(exc)})
        _json(output / "validation.json", validation)
        if stage == "parse_source":
            raise ValueError(f"Strict CSV parsing failed: {exc}") from exc
        raise
    finally:
        if connection is not None:
            connection.close()
        shutil.rmtree(scratch, ignore_errors=True)
        if success:
            database.unlink(missing_ok=True)
            Path(str(database) + ".wal").unlink(missing_ok=True)
        usage = {
            "category": category,
            "status": "complete" if success else "failed",
            "elapsed_seconds": time.monotonic() - started,
            "max_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            "memory_limit": memory_limit,
            "threads": int(threads),
            "duckdb_version": duckdb.__version__,
            "final_stage": stage,
        }
        _json(output / "resource_usage.json", usage)
    summary.update({"elapsed_seconds": usage["elapsed_seconds"], "max_rss_kib": usage["max_rss_kib"]})
    _json(output / "summary.json", summary)
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--category", required=True)
    parser.add_argument("--memory-limit", default="48GB")
    parser.add_argument("--threads", type=int, default=16)
    parser.add_argument("--temp-dir")
    arguments = parser.parse_args()
    try:
        result = process_category(**vars(arguments))
        print(json.dumps(result, allow_nan=False), flush=True)
        return 0
    except Exception:
        traceback.print_exc()
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
