"""Summarize recommendation overlap and future-review hits at matched widths."""
from decimal import Decimal, ROUND_HALF_UP
from math import isclose
from statistics import mean

from .data import LABELS, read_csv
from .sweep_charts import SweepChart

GRID = (10, 20, 40, 80, 160, 320, 480)
ORIGINAL_GRID = GRID[:5]


def grid():
    rows = read_csv("ef_unseen_summary.csv")
    data = {(r["category"], int(r["efSearch"])): r for r in rows}
    seeds = read_csv("ef_unseen_by_seed.csv")
    expected = {(cat, ef) for cat in LABELS for ef in GRID}
    if set(data) != expected or len(rows) != len(expected) or len(seeds) != 3 * len(expected):
        raise ValueError("Check results by category and search width.")
    for (category, ef), total in data.items():
        group = [r for r in seeds if r["category"] == category and int(r["efSearch"]) == ef]
        if (sorted(row["seed"] for row in group) != ["42", "43", "44"]
                or any(sum(int(row[key]) for row in group) != int(total[key])
                       for key in ("exact_slots", "overlap_slots", "hnsw_hits", "exact_hits"))
                or not isclose(float(total["overlap"]), int(total["overlap_slots"]) / int(total["exact_slots"]))
                or (ef == 160 and any(row["archived_list_verified"] != "True" for row in group))):
            raise ValueError(f"Inconsistent per-seed width summary: {category} / {ef}")
    return data


def future_hits_table():
    data = grid()
    return [["efSearch", *LABELS.values()]] + [
        [str(ef), *[data[cat, ef]["hnsw_hits"] for cat in LABELS]] for ef in GRID]


def percent_cell(ratio):
    return str((ratio * 100).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP))


def original_overlap_table():
    rows = read_csv("all_history_results/search_overlap.csv")
    table = [["efSearch", *LABELS.values(), "Mean"]]
    for ef in ORIGINAL_GRID:
        values = []
        for cat in LABELS:
            group = [r for r in rows if r["category"] == cat and int(r["efSearch"]) == ef]
            if sorted(r["seed"] for r in group) != ["42", "43", "44"]:
                raise ValueError(f"All three original seeds are required: {cat} / {ef}")
            values.append(mean(Decimal(r["test_ann_recall"]) for r in group))
        table.append([str(ef), *map(percent_cell, values), percent_cell(mean(values))])
    return table


def overlap_sweep_page():
    data = grid()
    chart = SweepChart(
        GRID,
        tuple((label, tuple(100 * float(data[cat, ef]["overlap"]) for ef in GRID)) for cat, label in LABELS.items()),
        (40, 60, 80, 100), "Exact–HNSW top-10 overlap (%)", ".2f", "%",
    )
    original = original_overlap_table()
    changes = [[100 * (float(data[c, b]["overlap"]) - float(data[c, a]["overlap"])) for c in LABELS]
               for a, b in ((10, 20), (160, 320))]
    return "Top-10 Overlap by Search Width and Category", [
        ("p", "efSearch is the width of HNSW’s search candidate list. Within each experiment we held the model and graph fixed for each category and seed. "
              "The original runs allowed previously reviewed items, while the follow-up runs filtered them."),
        ("h", "Original experiment: overlap with seen items allowed (%)"),
        ("table", original),
        ("note", f"Rows are search widths and columns are categories. Health’s value of {original[-1][1]}% at width 160 is the fraction of Exact’s top 10 "
                 "that HNSW also finds, averaged over users and seeds. The last column averages categories equally."),
        ("h", "Follow-up: overlap with previously reviewed items excluded (%)"),
        ("chart", chart),
        ("note", "The horizontal axis is the search width (log scale), and the vertical axis gives overlap. Each category and point uses 240,000 Exact slots "
                 "(8,000 users × ten items × three seeds). Hollow circles mark width 160. "
                 f"In Health, HNSW also found {float(data['Health_and_Household', 160]['overlap']):.2%} of those slots."),
        ("p", f"Overlap rose with width in all four filtered runs. From 10 to 20 the gains ranged from "
              f"{min(changes[0]):.1f} to {max(changes[0]):.1f} points; from 160 to 320 they ranged from "
              f"{min(changes[1]):.1f} to {max(changes[1]):.1f} points. Patio had the lowest overlap at every width."),
        ("note", "At width 160, rerun HNSW lists matched the archived lists across all categories and seeds. "
                 "Sources: all_history_results/search_overlap.csv, ef_unseen_summary.csv, and ef_unseen_by_seed.csv."),
    ]
