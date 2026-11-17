#!/usr/bin/env python3
"""Rebuild exact census tables, publication figures, and the English report.

This module reads category results, never the interaction CSVs. It can therefore
be rerun without repeating downloads, preprocessing, or statistical aggregation.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
from datetime import datetime, timezone
from pathlib import Path
from textwrap import fill


HISTORY_FIELDS = ["category", "train_history_length", "user_count"]
DEGREE_FIELDS = ["category", "degree", "item_count"]
CAPACITY_FIELDS = [
    "category", "train_history_length", "user_count", "validation_warm_users",
    "test_warm_users", "both_warm_users", "validation_candidates_min",
    "validation_candidates_max", "validation_candidates_mean",
    "validation_candidates_sum", "test_candidates_min", "test_candidates_max",
    "test_candidates_mean", "test_candidates_sum",
    "validation_candidates_ge10_users", "test_candidates_ge10_users",
    "validation_warm_candidates_ge10_users", "test_warm_candidates_ge10_users",
]
SUMMARY_FIELDS = [
    "category", "raw_users", "raw_items", "raw_interactions",
    "deduplicated_interactions", "duplicate_records_removed",
    "users_with_one_item", "users_with_two_items", "excluded_users",
    "retained_users", "train_interactions", "validation_interactions",
    "test_interactions", "train_items", "validation_cold_targets",
    "validation_cold_target_ratio", "test_cold_targets", "test_cold_target_ratio",
    "item_degree_one_ratio", "item_degree_le5_ratio", "item_degree_mean",
    "item_degree_median", "max_train_history",
]
COMPLETE_STATUSES = {"complete", "completed", "success", "succeeded"}
SOURCE_URL = "https://amazon-reviews-2023.github.io/data_processing/0core.html"


def read_json(path: Path, default=None):
    if not path.exists():
        return default
    with path.open(encoding="utf-8") as handle:
        return json.load(handle)


def read_csv(path: Path) -> list[dict]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def atomic_text(path: Path, text: str):
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def write_csv(path: Path, rows: list[dict], base_fields: list[str]):
    extras = sorted(set().union(*(r.keys() for r in rows)) - set(base_fields)) if rows else []
    tmp = path.with_name(path.name + ".tmp")
    with tmp.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=base_fields + extras)
        writer.writeheader()
        writer.writerows(rows)
    os.replace(tmp, path)


def category_state(manifest: dict) -> dict[str, dict]:
    entries = manifest.get("categories", {})
    if isinstance(entries, dict):
        return {name: value if isinstance(value, dict) else {"status": value}
                for name, value in entries.items()}
    if isinstance(entries, list):
        return {r.get("category", r.get("name")): r for r in entries
                if isinstance(r, dict) and r.get("category", r.get("name"))}
    return {}


def categories_from_config(config: dict, states: dict, root: Path) -> list[str]:
    configured = config.get("categories", config.get("target_categories", []))
    if configured:
        return [x if isinstance(x, str) else x.get("category", x.get("name"))
                for x in configured]
    if states:
        return list(states)
    return sorted(p.name for p in (root / "categories").glob("*") if p.is_dir())


def integer(row: dict, key: str, default=0) -> int:
    value = row.get(key)
    return int(value) if value not in (None, "") else default


def number(row: dict, key: str, default=0.0) -> float:
    value = row.get(key)
    return float(value) if value not in (None, "") else default


def fmt_int(value) -> str:
    return f"{int(value):,}"


def fmt_pct(value) -> str:
    return "undefined" if value is None or value == "" else f"{float(value):.2%}"


def human_bytes(value: int) -> str:
    for unit in ("B", "KiB", "MiB", "GiB", "TiB"):
        if value < 1024 or unit == "TiB":
            return f"{value:,.2f} {unit}"
        value /= 1024
    raise AssertionError("unreachable")


def directory_bytes(root: Path) -> int:
    total = 0
    for path in root.rglob("*"):
        if ".venv" in path.parts or "__pycache__" in path.parts:
            continue
        if path.is_file() and not path.is_symlink():
            total += path.stat().st_size
    return total


def place_scatter_labels(ax, annotations, marker_area=100):
    """Place numbered labels deterministically in display space, away from data.

    Distances are stored as point offsets, so PNG and SVG retain the layout.
    Prefer nearby positions and leader lines that do not pass through labels;
    a full-axes fallback also handles unusually dense or coincident points.
    """
    from matplotlib.path import Path as PlotPath
    from matplotlib.transforms import Bbox

    fig = ax.figure
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    pixels_per_point = renderer.points_to_pixels(1)
    frame = ax.get_window_extent(renderer).padded(-3 * pixels_per_point)
    marker_radius = (math.sqrt(marker_area) / 2 + 1) * pixels_per_point
    points = [ax.transData.transform(annotation.xy) for annotation in annotations]
    marker_boxes = [Bbox.from_bounds(x - marker_radius, y - marker_radius,
                                    2 * marker_radius, 2 * marker_radius)
                    for x, y in points]
    placed, leaders = [], []
    directions = [(1, 1), (-1, 1), (1, -1), (-1, -1),
                  (1, 0), (-1, 0), (0, 1), (0, -1)]
    for annotation, (x, y) in zip(annotations, points):
        measured = annotation.get_bbox_patch().get_window_extent(renderer)
        width, height = measured.width, measured.height
        candidates = [(x + dx * radius * pixels_per_point,
                       y + dy * radius * pixels_per_point)
                      for radius in range(12, 181, 6) for dx, dy in directions]
        # Near the plot edge, a local radial search can exhaust valid positions.
        # Grid positions make the fallback independent of random seeds or IDs.
        grid_step = 18 * pixels_per_point
        grid = [(frame.x0 + width / 2 + ix * grid_step,
                 frame.y0 + height / 2 + iy * grid_step)
                for ix in range(max(1, int(frame.width / grid_step)))
                for iy in range(max(1, int(frame.height / grid_step)))]
        candidates.extend(sorted(grid, key=lambda point: (point[0] - x)**2 + (point[1] - y)**2))
        selected, best_crossings = None, math.inf
        for cx, cy in candidates:
            box = Bbox.from_bounds(cx - width / 2, cy - height / 2,
                                   width, height).padded(2 * pixels_per_point)
            if not (frame.contains(box.x0, box.y0) and frame.contains(box.x1, box.y1)):
                continue
            if any(box.overlaps(other) for other in placed + marker_boxes):
                continue
            line = PlotPath([(x, y), (cx, cy)])
            crossings = (sum(line.intersects_bbox(other, filled=False) for other in placed)
                         + sum(prior.intersects_bbox(box, filled=False) for prior in leaders))
            if crossings < best_crossings:
                selected, best_crossings = (cx, cy, box, line), crossings
                if not crossings:
                    break
        if selected is None:
            raise RuntimeError("No non-overlapping position available for a scatter label")
        cx, cy, box, line = selected
        annotation.set_position(((cx - x) / pixels_per_point, (cy - y) / pixels_per_point))
        placed.append(box)
        leaders.append(line)


def make_figures(root: Path, summaries: list[dict], history: list[dict], degree: list[dict]):
    if not summaries:
        return []
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    from matplotlib.lines import Line2D
    from matplotlib.ticker import PercentFormatter

    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 10,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.titlesize": 12, "savefig.bbox": "tight", "svg.fonttype": "none",
    })
    figdir = root / "figures"
    figdir.mkdir(exist_ok=True)
    generated = []

    def save(fig, name):
        for ext in ("png", "svg"):
            path = figdir / f"{name}.{ext}"
            fig.savefig(path, dpi=180)
            generated.append(str(path.relative_to(root)))
        plt.close(fig)

    ordered = sorted(summaries, key=lambda row: number(row, "item_degree_le5_ratio"))
    labels = [row["category"] for row in ordered]
    y = np.arange(len(ordered))
    height = max(6, .36 * len(ordered) + 2.0)
    fig, ax = plt.subplots(figsize=(13, height))
    ax.barh(y - .16, [number(r, "item_degree_one_ratio") for r in ordered],
            height=.30, label="Exactly 1 training interaction", color="#2878a5")
    ax.barh(y + .16, [number(r, "item_degree_le5_ratio") for r in ordered],
            height=.30, label="At most 5 training interactions", color="#e4a541")
    ax.set_yticks(y, labels)
    ax.set_xlim(0, 1)
    ax.xaxis.set_major_formatter(PercentFormatter(1))
    ax.set_xlabel("Share of items in the training catalog")
    ax.set_title("Training item interaction sparsity by category")
    ax.grid(axis="x", alpha=.2)
    ax.legend(loc="lower right", frameon=True)
    fig.tight_layout()
    save(fig, "item_sparsity_by_category")

    ordered = sorted(summaries, key=lambda row: integer(row, "train_items"))
    y = np.arange(len(ordered))
    fig, axs = plt.subplots(1, 2, figsize=(17, height), sharey=True)
    for ax, key, color, title in zip(
        axs, ("train_items", "train_interactions"), ("#2878a5", "#4a9566"),
        ("Items in the training catalog", "Training interactions"),
    ):
        values = [integer(r, key) for r in ordered]
        ax.barh(y, values, color=color)
        if any(values):
            ax.set_xscale("log")
        ax.set_title(title)
        ax.set_xlabel("Count (log scale)")
        ax.grid(axis="x", alpha=.2)
    axs[0].set_yticks(y, [r["category"] for r in ordered])
    fig.suptitle("Training data scale by category", fontsize=15)
    fig.tight_layout()
    save(fig, "training_catalog_and_interactions")

    names = [row["category"] for row in summaries]

    def ccdf_panels(rows, count_key, value_key, xlabel, title, filename):
        # Every observed value participates in these exact survival curves.
        by_category = {name: [] for name in names}
        for row in rows:
            by_category[row["category"]].append((integer(row, value_key), integer(row, count_key)))
        xmax = max((integer(row, value_key) for row in rows), default=1)
        min_positive_fraction = min(
            (min(count for _, count in points) / sum(count for _, count in points)
             for points in by_category.values() if points), default=1,
        )
        columns = min(6, max(1, len(names)))
        nrows = math.ceil(len(names) / columns)
        fig, axes = plt.subplots(nrows, columns, figsize=(3.35 * columns, 2.85 * nrows),
                                 squeeze=False)
        for ax, name in zip(axes.flat, names):
            points = sorted(by_category[name])
            if points:
                x = np.asarray([a for a, _ in points], dtype=np.int64)
                counts = np.asarray([b for _, b in points], dtype=np.int64)
                survival = np.cumsum(counts[::-1], dtype=np.int64)[::-1] / int(counts.sum())
                ax.step(x, survival, where="pre", color="#2878a5", linewidth=1.5)
                ax.set_xscale("log")
                ax.set_yscale("log")
                ax.set_ylim(max(min_positive_fraction * .75, 1e-12), 1.12)
                ax.set_xlim(.8, max(1.2, xmax * 1.1))
            else:
                ax.text(.5, .5, "No retained observations", transform=ax.transAxes,
                        ha="center", va="center", fontsize=9)
            ax.set_title(fill(name.replace("_", " "), width=29), fontsize=9)
            ax.grid(alpha=.18, which="both")
            ax.tick_params(labelsize=8)
            ax.set_xlabel(xlabel, fontsize=8)
            ax.set_ylabel("Fraction at or above x", fontsize=8)
        for ax in list(axes.flat)[len(names):]:
            ax.axis("off")
        fig.suptitle(title + "\nExact full-support CCDF; logarithmic axes use common limits", fontsize=14)
        fig.tight_layout(rect=(0, 0, 1, .96))
        save(fig, filename)

    ccdf_panels(history, "user_count", "train_history_length", "Training history length h",
                "User training history distributions across categories",
                "user_history_distributions")
    ccdf_panels(degree, "item_count", "degree", "Training interactions per item",
                "Training item interaction distributions across categories",
                "item_degree_distributions")

    # The numbered legend keeps every category identifiable without overlapping
    # long category names at tightly clustered scatter positions.
    palette = list(plt.get_cmap("tab20").colors) + list(plt.get_cmap("tab20b").colors)
    fig, ax = plt.subplots(figsize=(21, 12))
    fig.subplots_adjust(left=.08, right=.57, top=.92, bottom=.12)
    handles, annotations = [], []
    for index, row in enumerate(summaries, 1):
        color = palette[(index - 1) % len(palette)]
        x, y_value = number(row, "item_degree_le5_ratio"), integer(row, "train_items")
        ax.scatter(x, y_value, s=100, color=color, edgecolor="white", linewidth=.7,
                   zorder=3)
        annotations.append(ax.annotate(
            str(index), (x, y_value), xytext=(12, 12), textcoords="offset points",
            fontsize=9, color="#222222", ha="center", va="center",
            bbox={"facecolor": "white", "edgecolor": "none", "alpha": .9, "pad": .5},
            arrowprops={"arrowstyle": "-", "color": "#666666", "linewidth": .6,
                        "shrinkA": 2, "shrinkB": 5}, zorder=4))
        handles.append(Line2D([], [], marker="o", linestyle="", color=color,
                              label=f"{index:02d}  {row['category']}", markersize=7))
    if any(integer(row, "train_items") > 0 for row in summaries):
        ax.set_yscale("log")
    ax.set_xlim(-.025, 1.025)
    ax.xaxis.set_major_formatter(PercentFormatter(1))
    ax.set_xlabel("Share of training items with at most 5 interactions")
    ax.set_ylabel("Number of training items (log scale)")
    ax.set_title("Item interaction sparsity and training catalog size", pad=18)
    ax.grid(alpha=.22, which="both")
    ax.legend(handles=handles, loc="center left", bbox_to_anchor=(1.04, .5),
              frameon=False, fontsize=10, labelspacing=.75,
              title="One point per category", title_fontsize=12)
    place_scatter_labels(ax, annotations)
    save(fig, "item_sparsity_vs_catalog_size")
    return generated


def describe_resources(root: Path, manifest: dict) -> tuple[list[str], dict]:
    usage = read_csv(root / "resource_usage.csv") if (root / "resource_usage.csv").exists() else []
    elapsed_keys = ("cumulative_total_seconds", "elapsed_seconds", "total_seconds",
                    "category_elapsed_seconds", "process_elapsed_seconds")
    peak_keys = ("cumulative_max_rss_kib", "max_rss_kib", "peak_rss_kib", "max_rss_kb", "max_rss_kbytes")
    elapsed_values, peak_values = [], []
    for row in usage:
        for key in elapsed_keys:
            if row.get(key) not in (None, ""):
                elapsed_values.append(float(row[key])); break
        for key in peak_keys:
            if row.get(key) not in (None, ""):
                peak_values.append(float(row[key])); break
    scheduler_peaks = [float(run["scheduler_max_rss_kib"]) for run in manifest.get("runs", [])
                       if run.get("scheduler_max_rss_kib") not in (None, "")]
    category_peak = max(peak_values, default=0)
    scheduler_peak = max(scheduler_peaks, default=0)
    overall_peak = max(category_peak, scheduler_peak)
    details = {
        "resource_rows": len(usage), "recorded_category_elapsed_seconds": sum(elapsed_values),
        "max_category_rss_kib": category_peak, "max_scheduler_rss_kib": scheduler_peak,
        "max_recorded_rss_kib": overall_peak,
    }
    lines = []
    if elapsed_values:
        lines.append(f"The sum of recorded per-category elapsed times across recorded attempts is **{sum(elapsed_values):,.2f} seconds** "
                     f"({sum(elapsed_values) / 3600:,.2f} hours); the precise timer scope is documented in `resource_usage.csv` and README.")
    if peak_values:
        lines.append(f"The largest recorded category process peak RSS across recorded attempts is "
                     f"**{human_bytes(int(category_peak * 1024))}** ({category_peak:,.0f} KiB). "
                     "Cumulative resource columns include earlier attempts, including interrupted or failed attempts "
                     "for which measurements were recovered. RSS is measured memory use, not reserved Slurm memory.")
    if scheduler_peaks:
        lines.append(f"The largest recovered scheduler RSS measurement across recorded Slurm runs is "
                     f"**{human_bytes(int(scheduler_peak * 1024))}** ({scheduler_peak:,.0f} KiB). "
                     f"The largest available category-process or scheduler measurement is "
                     f"**{human_bytes(int(overall_peak * 1024))}** ({overall_peak:,.0f} KiB).")
    for key, label in (("cumulative_download_seconds", "downloads"),
                       ("cumulative_processing_seconds", "category processing")):
        values = [float(row[key]) for row in usage if row.get(key) not in (None, "")]
        if values:
            total = sum(values)
            details[key] = total
            lines.append(f"Cumulative recorded time for {label}: **{total:,.2f} seconds**.")
    run_start = manifest.get("started_at", manifest.get("run_started_at"))
    run_end = manifest.get("completed_at", manifest.get("finished_at", manifest.get("run_completed_at")))
    if manifest.get("elapsed_seconds") is not None:
        elapsed = float(manifest["elapsed_seconds"])
        lines.append(f"The orchestrator records **{elapsed:,.2f} seconds** ({elapsed / 3600:,.2f} hours) "
                     "of actual total execution time across its invocations, including downloads and category processing.")
        details["wall_seconds"] = elapsed
    elif run_start and run_end:
        try:
            delta = (datetime.fromisoformat(str(run_end).replace("Z", "+00:00")) -
                     datetime.fromisoformat(str(run_start).replace("Z", "+00:00"))).total_seconds()
            if delta >= 0:
                lines.append(f"Recorded end-to-end wall time: **{delta:,.2f} seconds** ({delta / 3600:,.2f} hours).")
                details["wall_seconds"] = delta
        except (ValueError, TypeError):
            pass
    if not usage:
        lines.append("Per-category resource measurements are not yet available.")
    return lines, details


def make_report(root: Path, config: dict, manifest: dict, targets: list[str], states: dict,
                summaries: list[dict], capacities: list[dict], histories: list[dict],
                degrees: list[dict], figures: list[str]) -> dict:
    completed_names = {row["category"] for row in summaries}
    incomplete = [(name, states.get(name, {}).get("status", "pending"))
                  for name in targets if name not in completed_names]
    failed = [(name, entry) for name, entry in states.items()
              if str(entry.get("status", "")).lower() in {"failed", "failure", "error"}]
    complete = len(completed_names) == len(targets) and bool(targets)
    status = "COMPLETE" if complete else "PARTIAL — not a completed census"
    generated_at = datetime.now(timezone.utc).isoformat()
    lines = [
        "# Amazon Reviews 2023: full-category preprocessing and descriptive census", "",
        f"**Status: {status}.** {len(completed_names)} of {len(targets)} target categories have completed results; "
        f"{len(failed)} categories currently have a failed status.", "",
        f"Report regenerated at {generated_at}. The target is the 33 named categories, excluding `Unknown`. "
        "A category is retained regardless of how many users have any particular history length.", "",
        "## Research scope and data provenance", "",
        "This census describes the data that may support a later comparison of exact and approximate nearest-neighbor "
        "recommendation retrieval. It does not train BPR, generate embeddings, create retrieval indexes, run Exact or ANN "
        "search, select an evaluation sample size or user split ratio, restrict the evaluation to selected history lengths, "
        "or choose final experimental categories. No recommendation quality, search accuracy, or retrieval speed was measured.", "",
        f"The source is the official [deduplicated 0-core rating-only release]({SOURCE_URL}), before the release's supplied "
        "train/validation/test splits. Each source category is processed in full, independently. Reviews are observed "
        "interactions; no rating-value filter, item-frequency filter, or 5-core filter is applied. "
        "The downloaded file URLs, byte sizes, SHA-256 digests, runtime environment, processing settings and category states "
        "are recorded in `manifest.json` and `config.json`.", "",
        "## Shared preprocessing policy", "",
        "For every user–item pair, keep the earliest timestamp. Sort each user's resulting unique items by ascending "
        "timestamp and then lexicographic item ID for equal timestamps. Retain users with at least three unique items. "
        "The last item is the test target, the preceding item is the validation target, and every earlier item is a "
        "training interaction. Training history length h is the number of unique training items left for that user. "
        "Users with one or two unique items are counted separately and excluded from all three retained-user splits.", "",
        "The candidate catalog contains exactly the items appearing at least once in training. A validation or test "
        "target outside this catalog is a cold target. Each cold-target ratio uses retained users as its denominator, "
        "because each retained user has exactly one validation target and one test target. "
        "Invalid-row findings and processing disposition are preserved per category; parser errors and invalid required "
        "fields must be resolved rather than silently omitted.", "",
        "## Category scale and item interaction distributions", "",
    ]
    if summaries:
        totals = {key: sum(integer(row, key) for row in summaries) for key in (
            "raw_interactions", "raw_users", "raw_items", "deduplicated_interactions",
            "retained_users", "train_interactions", "train_items", "duplicate_records_removed", "excluded_users")}
        lines += [
            f"Completed categories contain **{fmt_int(totals['raw_interactions'])} source interactions**, "
            f"**{fmt_int(totals['deduplicated_interactions'])} unique user–item interactions**, "
            f"**{fmt_int(totals['retained_users'])} retained category–user memberships**, "
            f"and **{fmt_int(totals['train_interactions'])} training interactions**. "
            f"The sums of raw users, raw items and training items are {fmt_int(totals['raw_users'])}, "
            f"{fmt_int(totals['raw_items'])} and {fmt_int(totals['train_items'])}, respectively. "
            "These are sums over independent categories, not globally deduplicated people or products.", "",
            f"Additional pair deduplication removed {fmt_int(totals['duplicate_records_removed'])} records, and the "
            f"minimum-three-unique-items policy excluded {fmt_int(totals['excluded_users'])} category–user memberships.", "",
            "The table uses training items as the denominator for both sparse-item ratios. CSV ratios are numeric "
            "fractions in [0, 1]; percentages below are a presentation conversion. Item means and medians count "
            "training interactions per item. The median is exact, including the arithmetic mean of the two middle "
            "degrees when the catalog size is even.", "",
            "| Category | Raw interactions | Retained users | Training interactions | Training items | Degree = 1 | Degree ≤ 5 | Mean degree | Median degree |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for row in summaries:
            lines.append(f"| {row['category']} | {fmt_int(integer(row, 'raw_interactions'))} | "
                         f"{fmt_int(integer(row, 'retained_users'))} | {fmt_int(integer(row, 'train_interactions'))} | "
                         f"{fmt_int(integer(row, 'train_items'))} | {fmt_pct(row.get('item_degree_one_ratio'))} | "
                         f"{fmt_pct(row.get('item_degree_le5_ratio'))} | "
                         f"{number(row, 'item_degree_mean'):.3f} | {number(row, 'item_degree_median'):g} |")
        eligible = [r for r in summaries if integer(r, "train_items")]
        if eligible:
            low = min(eligible, key=lambda r: number(r, "item_degree_le5_ratio"))
            high = max(eligible, key=lambda r: number(r, "item_degree_le5_ratio"))
            smallest = min(eligible, key=lambda r: integer(r, "train_items"))
            largest = max(eligible, key=lambda r: integer(r, "train_items"))
            singleton_low = min(eligible, key=lambda r: number(r, "item_degree_one_ratio"))
            singleton_high = max(eligible, key=lambda r: number(r, "item_degree_one_ratio"))
            lines += ["", f"The share of items with at most five training interactions ranges from "
                      f"**{fmt_pct(low['item_degree_le5_ratio'])}** in `{low['category']}` to "
                      f"**{fmt_pct(high['item_degree_le5_ratio'])}** in `{high['category']}`. "
                      f"The singleton share ranges from {fmt_pct(singleton_low['item_degree_one_ratio'])} in "
                      f"`{singleton_low['category']}` to {fmt_pct(singleton_high['item_degree_one_ratio'])} in "
                      f"`{singleton_high['category']}`. Training catalog sizes range from "
                      f"**{fmt_int(integer(smallest, 'train_items'))}** (`{smallest['category']}`) to "
                      f"**{fmt_int(integer(largest, 'train_items'))}** (`{largest['category']}`). "
                      "These describe observed sparsity and scale; they do not establish a relationship with unmeasured "
                      "retrieval outcomes."]
    else:
        lines += ["No category has a completed, eligible result at report generation time."]

    lines += ["", "## Full user history and evaluation capacity", "",
              "`user_history_histogram.csv` contains every observed h for every completed category, without clipping "
              "or a history-length cap. `evaluation_capacity.csv` adds validation-warm, test-warm and both-warm user "
              "counts at each h. A warm target means that it occurs in the training catalog; it does not imply that "
              "a trained model has predicted it successfully.", "",
              "Let C be training catalog size. Validation excludes the h training items already seen, so its candidate "
              "count is C − h. Test excludes those training items and the validation item if that validation item belongs "
              "to the training catalog, so its candidate count is C − h − 1(validation target is warm). "
              "The targets remain in the candidate set when warm because each user's retained items are distinct. "
              "The CSV provides minimum, maximum, mean and sum of candidate counts, counts with at least ten candidates, "
              "and counts that simultaneously have a warm target and at least ten candidates. These are measured capacities, "
              "not category acceptance criteria."]
    if histories:
        global_history: dict[int, int] = {}
        for row in histories:
            h = integer(row, "train_history_length")
            global_history[h] = global_history.get(h, 0) + integer(row, "user_count")
        total_users = sum(global_history.values())
        modal_h = max(global_history, key=global_history.get)
        lines += ["", f"Across completed categories, observed h spans **{min(global_history):,}–{max(global_history):,}**. "
                  f"The most frequent exact length is **h = {modal_h:,}**, with "
                  f"**{global_history[modal_h]:,}** category–user memberships "
                  f"({global_history[modal_h] / total_users:.2%} of retained memberships). "
                  "Counts at an exact h need not decrease monotonically; the full histograms and their survival curves "
                  "show the actual support and tail.", "",
                  "The following exact lengths are descriptive reference points only. They do not specify the lengths "
                  "to compare or a minimum evaluation population. A zero means no user at that exact length in the "
                  "completed categories.", "",
                  "| Exact h | Categories with users | Users | Warm validation targets | Warm test targets | Validation candidates ≥ 10 | Test candidates ≥ 10 |",
                  "|---:|---:|---:|---:|---:|---:|---:|"]
        examples = sorted(set([1, 2, 5, 10, 20, 50, 100, max(global_history)]))
        for h in examples:
            rows = [r for r in capacities if integer(r, "train_history_length") == h]
            keys = ("user_count", "validation_warm_users", "test_warm_users",
                    "validation_candidates_ge10_users", "test_candidates_ge10_users")
            counts = [sum(integer(r, key) for r in rows) for key in keys]
            lines.append("| " + " | ".join([str(h), str(len(rows))] + [fmt_int(x) for x in counts]) + " |")
        lines += ["", "The full category-specific CSV remains the source for any later choice of history length or "
                  "evaluation population; this cross-category sum does not imply users can be pooled across categories."]

    lines += ["", "## Cold targets", "",
              "Cold targets are counted separately for validation and test, using the corresponding category's "
              "retained-user count as denominator. A cold target is absent from the training candidate catalog and "
              "therefore unavailable to a retrieval evaluation restricted to that catalog. It is still retained in "
              "the census and capacity counts."]
    cold_eligible = [r for r in summaries if integer(r, "retained_users")]
    if cold_eligible:
        lines += ["", "Categories below are ordered by test cold-target ratio (all category values are in `category_summary.csv`).", "",
                  "| Category | Retained users | Validation cold targets | Validation cold ratio | Test cold targets | Test cold ratio |",
                  "|---|---:|---:|---:|---:|---:|"]
        for row in sorted(cold_eligible, key=lambda r: number(r, "test_cold_target_ratio"), reverse=True):
            lines.append(f"| {row['category']} | {fmt_int(integer(row, 'retained_users'))} | "
                         f"{fmt_int(integer(row, 'validation_cold_targets'))} | {fmt_pct(row.get('validation_cold_target_ratio'))} | "
                         f"{fmt_int(integer(row, 'test_cold_targets'))} | {fmt_pct(row.get('test_cold_target_ratio'))} |")
        val_top = max(cold_eligible, key=lambda r: number(r, "validation_cold_target_ratio"))
        test_top = max(cold_eligible, key=lambda r: number(r, "test_cold_target_ratio"))
        lines += ["", f"The highest observed validation cold-target ratio is {fmt_pct(val_top['validation_cold_target_ratio'])} "
                  f"in `{val_top['category']}`; the highest test ratio is {fmt_pct(test_top['test_cold_target_ratio'])} "
                  f"in `{test_top['category']}`. These ratios describe catalog availability, not model performance."]

    lines += ["", "## Verification", "",
              "The synthetic test suite covers deduplication, timestamp ordering and item-ID ties, split assignment, cold "
              "targets, histograms, means, exact medians and ratios. The execution log is `evidence/synthetic_tests.log`; "
              "the full run is launched after that suite passes. Each completed category's "
              "`validation.json` records checks on the real full-category result. The required identities are:", "",
              "- Item histogram counts sum to training catalog size; degree-weighted counts sum to training interactions.",
              "- User history histogram counts sum to retained users; h-weighted counts sum to training interactions.",
              "- Every retained user has one validation and one test record.",
              "- A user's training, validation and test items do not overlap; split chronology follows the common order.", ""]
    synthetic = read_json(root / "evidence" / "synthetic_tests.json", {})
    if synthetic:
        test_count = synthetic.get("tests_run")
        count_text = f"{int(test_count):,} tests" if test_count is not None else "the synthetic tests"
        lines += [f"The recorded synthetic validation status is **{synthetic.get('status', 'unrecorded')}** "
                  f"for {count_text}, with {integer(synthetic, 'failures'):,} failures and "
                  f"{integer(synthetic, 'errors'):,} errors. "
                  "See `evidence/synthetic_tests.json` and `evidence/synthetic_tests.log` for the "
                  "execution details and source fingerprints.", ""]
    independent = read_json(root / "evidence" / "actual_census_independent_validation.json", {})
    if independent:
        independent_passed = (independent.get("status") == "passed" and
                              integer(independent, "checks_failed") == 0)
        outcome = "passed" if independent_passed else str(independent.get("status", "unresolved"))
        lines += [f"Independent verification of the **complete real `{independent.get('category', 'unrecorded')}` "
                  f"source** ({integer(independent, 'source_rows'):,} rows) recorded **{outcome}**, with "
                  f"**{integer(independent, 'checks_passed'):,} passing comparisons** and "
                  f"{integer(independent, 'checks_failed'):,} failed comparisons. "
                  f"{independent.get('method', '')} "
                  "This is a full-category cross-check against an independent implementation, not a "
                  "prefix or sample estimate and not an independent reimplementation of all 33 category runs. "
                  "See `evidence/actual_census_independent_validation.json` for the exact source and "
                  "implementation hashes and every comparison.", ""]
    saved_audit = read_json(root / "evidence" / "final_results_audit.json", {})
    if saved_audit:
        lines += [
            f"A separate audit of the saved census artifacts recorded **{saved_audit.get('status', 'unrecorded')}**, "
            f"with **{integer(saved_audit, 'checks_passed'):,}/{integer(saved_audit, 'checks_run'):,} passing checks** "
            f"and {integer(saved_audit, 'checks_failed'):,} failed checks across "
            f"{len(saved_audit.get('categories', [])):,} category entries. "
            f"Recorded audit method: {saved_audit.get('method', 'See the audit evidence.')} "
            "This audit recomputes accounting and distribution statistics from saved full-support results and "
            "checks result-file integrity; it does not independently rescan the original interaction rows. "
            f"Source verification scope: {saved_audit.get('source_verification', 'See the audit evidence.')} "
            "See [final_results_audit.json](evidence/final_results_audit.json) for the recorded status, "
            "every check outcome, timestamps and fingerprints.", "",
        ]
    available_validations = sum((root / "categories" / name / "validation.json").exists() for name in completed_names)
    lines.append(f"Validation records are present for **{available_validations}/{len(completed_names)}** completed categories. "
                 "The machine-readable records contain the actual check outcomes; completion requires the worker checks to pass.")

    resource_lines, resource_details = describe_resources(root, manifest)
    storage = directory_bytes(root)
    production_storage = manifest.get("storage", {}).get("total_bytes_excluding_venv")
    lines += ["", "## Execution resources and storage", ""]
    env = manifest.get("environment", {})
    if env:
        cpu_description = str(env.get("cpu", ""))
        cpu_model = next((line.split(":", 1)[1].strip() for line in cpu_description.splitlines()
                          if line.lower().startswith("model name:")), "See recorded lscpu output")
        memory = env.get("memory", {})
        lines += [
            "| Environment property | Recorded value |", "|---|---|",
            f"| Host | {env.get('hostname', 'unrecorded')} |",
            f"| Operating system | {str(env.get('platform', 'unrecorded')).replace('|', '/')} |",
            f"| Python | {str(env.get('python', 'unrecorded')).splitlines()[0]} |",
            f"| CPU model | {cpu_model} |",
            f"| Logical CPUs on host | {env.get('logical_cpus', 'unrecorded')} |",
            f"| Available CPU affinity count | {env.get('available_affinity_cpus', 'unrecorded')} |",
            f"| Slurm CPUs per task | {env.get('slurm', {}).get('SLURM_CPUS_PER_TASK', 'unrecorded')} |",
            f"| RAM available at capture | {human_bytes(int(memory.get('MemAvailable_kib', 0)) * 1024)} |",
            f"| Total host RAM | {human_bytes(int(memory.get('MemTotal_kib', 0)) * 1024)} |",
            f"| DuckDB | {env.get('duckdb', 'unrecorded')} |", "",
        ]
    lines += resource_lines
    if production_storage is not None:
        lines += ["", f"The authoritative execution manifest records **{human_bytes(int(production_storage))}** "
                  f"({int(production_storage):,} bytes) of production storage excluding the virtual environment and "
                  "bytecode caches. This preserved measurement includes the retained original sources on GSDS; "
                  "it remains applicable when this report is regenerated from a local copy of the small results."]
    inclusive_storage = manifest.get("storage", {}).get("total_regular_file_bytes_including_environment")
    if inclusive_storage is not None:
        lines += ["", f"Including the installed virtual environment and bytecode caches, the final GSDS "
                  f"regular-file snapshot totals **{human_bytes(int(inclusive_storage))}** "
                  f"({int(inclusive_storage):,} bytes). Symlink targets are excluded."]
    lines += ["", f"The current report working tree contains **{human_bytes(storage)}** of regular-file bytes "
              f"({storage:,} bytes, measured during report generation; virtual environments, bytecode caches and "
              "symlink targets are not counted). "
              "This includes retained sources and intermediates when they are inside this working tree. "
              "A synchronized results copy can be smaller than the authoritative GSDS execution directory. "
              "`manifest.json` records the execution environment and resource policy. Categories run sequentially "
              "in separate worker processes so their working memory is returned between categories; no collection "
              "of all categories' preprocessed interactions is kept in RAM.", "",
              "## Deliverables and regeneration", "",
              "- `category_summary.csv`: full source/split sizes, excluded users and duplicate counts, training degree "
              "statistics and separate cold-target rates.",
              "- `evaluation_capacity.csv`: every observed h, user and warm-target counts, candidate counts and "
              "capacity for ten recommendations; no pass/fail population threshold.",
              "- `user_history_histogram.csv` and `item_degree_histogram.csv`: exact full-support discrete histograms.",
              "- `resource_usage.csv`, `manifest.json`, `config.json` and category audit records: execution and provenance.",
              "- `figures/`: matching PNG and SVG figures; numbered scatter markers map to the full category legend.", "",
              "All ratio columns are dimensionless fractions in [0, 1], counts are integer observations, timestamps "
              "follow the source's millisecond representation, elapsed times are seconds, and process RSS is recorded "
              "in KiB. Undefined ratios for an empty denominator are recorded as null/empty, not zero.", "",
              "Rebuild tables, figures and this report from completed category outputs without rereading source interactions:", "",
              "```bash", "python src/report.py --root .", "```", "",
              "For installation, the full census command and safe resume behavior, see `README.md`.", "",
              "## Figures", ""]
    figure_captions = {
        "item_sparsity_by_category": "Fraction of training items with exactly one or at most five interactions.",
        "training_catalog_and_interactions": "Training catalog and interaction counts, with logarithmic count axes.",
        "user_history_distributions": "Every observed user history length contributes to these exact survival curves; shared axis limits support comparison.",
        "item_degree_distributions": "Every observed item degree contributes to these exact survival curves; shared axis limits support comparison.",
        "item_sparsity_vs_catalog_size": "One point per category; sparse-item fraction on x and training catalog size on logarithmic y. The complete numbered legend identifies all categories.",
    }
    for filename in figures:
        if filename.endswith(".png"):
            caption = figure_captions.get(Path(filename).stem, Path(filename).stem)
            lines += [f"![{caption}]({filename})", "", caption, ""]
    lines += [
              "## Remaining experimental decisions", "",
              "Evaluation population size, user split proportions (if any), compared history lengths and final "
              "experimental categories remain open for the next stage. The observed differences in data sparsity, "
              "catalog size, available users and cold-target rates can inform that design, but this census alone "
              "does not determine recommendation quality, Exact–ANN accuracy differences, or search latency."]
    if incomplete:
        lines += ["", "## Incomplete categories", "",
                  "The census is incomplete. Completed-category tables above must not be described as all 33 categories.", "",
                  "| Category | Current status | Recorded reason |", "|---|---|---|"]
        for name, state in incomplete:
            entry = states.get(name, {})
            reason = str(entry.get("error", entry.get("failure_reason", entry.get("reason", "")))).replace("|", "\\|").replace("\n", " ")
            lines.append(f"| {name} | {state} | {reason} |")
    atomic_text(root / "report.md", "\n".join(lines) + "\n")
    return {"status": "complete" if complete else "partial", "completed_categories": len(completed_names),
            "target_categories": len(targets), "failed_categories": len(failed),
            "storage_bytes": int(production_storage) if production_storage is not None else storage,
            "current_tree_storage_bytes": storage, "figures": figures, **resource_details}


def regenerate(root: str | Path) -> dict:
    root = Path(root).resolve()
    config = read_json(root / "config.json", {})
    manifest = read_json(root / "manifest.json", {})
    states = category_state(manifest)
    targets = categories_from_config(config, states, root)
    summaries, capacities, histories, degrees = [], [], [], []
    for name in targets:
        category_dir = root / "categories" / name
        state = str(states.get(name, {}).get("status", "")).lower()
        if states and state not in COMPLETE_STATUSES:
            continue
        if not states and not (category_dir / "summary.json").exists():
            continue
        summary = read_json(category_dir / "summary.json")
        if summary is None:
            raise RuntimeError(f"Category {name} is marked complete but has no summary.json")
        summary.setdefault("category", name)
        if summary["category"] != name:
            raise ValueError(f"Category mismatch in {category_dir / 'summary.json'}")
        validation = read_json(category_dir / "validation.json", {})
        if validation.get("all_checks_passed") is not True:
            raise ValueError(f"Category {name} is marked complete but validation.json does not confirm all checks passed")
        if validation.get("category", name) != name:
            raise ValueError(f"Category mismatch in {category_dir / 'validation.json'}")
        summaries.append(summary)
        for filename, output in (("evaluation_capacity.csv", capacities),
                                 ("user_history_histogram.csv", histories),
                                 ("item_degree_histogram.csv", degrees)):
            rows = read_csv(category_dir / filename)
            if any(row["category"] != name for row in rows):
                raise ValueError(f"Category mismatch in {category_dir / filename}")
            output.extend(rows)
    # Regeneration checks the core accounting identities again from saved files.
    for summary in summaries:
        name = summary["category"]
        h_rows = [r for r in histories if r["category"] == name]
        d_rows = [r for r in degrees if r["category"] == name]
        e_rows = [r for r in capacities if r["category"] == name]
        checks = {
            "user histogram count": sum(integer(r, "user_count") for r in h_rows) == integer(summary, "retained_users"),
            "user histogram weighted sum": sum(integer(r, "user_count") * integer(r, "train_history_length") for r in h_rows) == integer(summary, "train_interactions"),
            "item histogram count": sum(integer(r, "item_count") for r in d_rows) == integer(summary, "train_items"),
            "item histogram weighted sum": sum(integer(r, "item_count") * integer(r, "degree") for r in d_rows) == integer(summary, "train_interactions"),
            "evaluation capacity count": sum(integer(r, "user_count") for r in e_rows) == integer(summary, "retained_users"),
            "one validation per retained user": integer(summary, "validation_interactions") == integer(summary, "retained_users"),
            "one test per retained user": integer(summary, "test_interactions") == integer(summary, "retained_users"),
        }
        failed = [check for check, passed in checks.items() if not passed]
        if failed:
            raise ValueError(f"Saved result accounting check failed for {name}: {', '.join(failed)}")
    write_csv(root / "category_summary.csv", summaries, SUMMARY_FIELDS)
    write_csv(root / "evaluation_capacity.csv", capacities, CAPACITY_FIELDS)
    write_csv(root / "user_history_histogram.csv", histories, HISTORY_FIELDS)
    write_csv(root / "item_degree_histogram.csv", degrees, DEGREE_FIELDS)
    figures = make_figures(root, summaries, histories, degrees)
    return make_report(root, config, manifest, targets, states, summaries, capacities,
                       histories, degrees, figures)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    args = parser.parse_args()
    print(json.dumps(regenerate(args.root), indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
