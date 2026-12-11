"""Category screening, search settings, and overlap at a common search width."""
from decimal import Decimal, ROUND_HALF_UP
from math import isclose
from statistics import mean

from .data import LABELS, read_csv


def pct(value):
    percent = Decimal(str(value)) * 100
    return f"{percent.quantize(Decimal('0.01'), rounding=ROUND_HALF_UP)}%"


def design_page():
    census = {r["category"]: r for r in read_csv("selection_census.csv")}
    splits = {r["category"]: r for r in read_csv("all_history_results/splits.csv") if r["split"] == "test"}
    if len(census) != 33 or set(splits) != set(LABELS):
        raise ValueError("Check the category screening data and test split.")
    catalog_sizes = [int(r["train_items"]) for r in census.values()]
    rare_shares = [float(r["item_degree_le5_ratio"]) for r in census.values()]
    histories = [float(census[c]["mean_train_history"]) for c in LABELS]
    table = [["Category", "Screening items", "Screening rare share", "Experiment items", "Experiment rare share"]]
    for category, label in LABELS.items():
        old, new = census[category], splits[category]
        table.append([label, f"{int(old['train_items']):,}", pct(old["item_degree_le5_ratio"]),
                      f"{int(new['train_items']):,}", pct(new["train_item_degree_le5_ratio"])])
    return "Category Selection and Common Search Settings", [
        ("h", "Four categories with comparable catalog sizes and user histories"),
        ("p", f"We screened {len(census)} Amazon Reviews 2023 categories by holding out the last two items per user. "
              f"Training catalogs ranged from {min(catalog_sizes):,} to {max(catalog_sizes):,} items, and the share with 1–5 reviewers ranged from "
              f"{min(rare_shares):.2%} to {max(rare_shares):.2%}. We chose one category from each 5-point band between 65% and 85% rare share. "
              f"The four selected catalogs had about 500,000 training items and {min(histories):.2f}–{max(histories):.2f} training items per user on average."),
        ("table", table),
        ("note", f"Each row is a category. The first two numeric columns show the screening catalog. The last two use the temporal split in the main experiment. In Health, {table[1][4]} of the {table[1][3]} training items had 1–5 reviewers."),
        ("h", "Training, validation, and test splits"),
        ("p", "We retained each user’s first review of each item and kept users with at least three distinct items. "
              "We trained on the first 80% in chronological order, rounded down, while holding out at least the last two items. All post-training items were future targets. "
              "We sampled disjoint sets of 2,000 validation and 8,000 test users per category."),
        ("h", "Models and search width"),
        ("p", "We trained 64-dimensional BPR for 50 Adam epochs. Exact and HNSW used the same user vectors, item vectors, and item biases for seeds 42, 43, and 44. "
              "HNSW used M=32 and efConstruction=40. Popularity ranked items by their number of training reviewers."),
        ("p", "The main category comparison uses efSearch=160, the largest width shared by the four categories in the original experiment. "
              "We varied the width together across categories only in the width sweep."),
    ]


def category_overlap_page():
    def fixed_rows(filename):
        rows = [row for row in read_csv(filename) if row["efSearch"] == "160"]
        if len(rows) != len(LABELS) or {row["category"] for row in rows} != set(LABELS):
            raise ValueError(f"Check the common-width results: {filename}")
        return {row["category"]: row for row in rows}

    validation = fixed_rows("search_validation.csv")
    tests = fixed_rows("search_settings.csv")
    metrics = fixed_rows("ef160_comparison.csv")
    slots = fixed_rows("ef_unseen_summary.csv")["Health_and_Household"]
    original = [r for r in read_csv("all_history_results/search_overlap.csv") if r["efSearch"] == "160"]
    table = [["Category", "Validation, seen allowed", "Test, seen allowed", "Test, seen excluded"]]
    filter_gaps, repeat_gaps = [], []
    for cat, label in LABELS.items():
        v, test, m = validation[cat], tests[cat], metrics[cat]
        raw, filtered = float(test["test_raw_overlap"]), float(test["test_filtered_overlap"])
        val = float(v["three_seed_mean_raw_overlap"])
        if (test["seeds"] != "42,43,44" or int(test["hnsw_users_across_seeds"]) != 24000
                or not isclose(val, mean(float(v[f"seed_{s}"]) for s in (42, 43, 44)))
                or not isclose(filtered, float(m["filtered_top10_overlap"]))):
            raise ValueError(f"Check the common search width and measured overlap for {label}.")
        table.append([label, pct(val), pct(raw), pct(filtered)])
        filter_gaps.append(100 * (filtered - raw))
        first = mean(float(r["test_ann_recall"]) for r in original if r["category"] == cat)
        repeat_gaps.append(100 * abs(first - raw))
    patio = metrics["Patio_Lawn_and_Garden"]
    arts = metrics["Arts_Crafts_and_Sewing"]
    return "Catalog Rarity and Overall Top-10 Overlap", [
        ("p", "We compared four categories with different catalog rare shares at a fixed search width of 160. "
              "After excluding previously reviewed items, the category orders by rare share and by Exact–HNSW overlap differed."),
        ("figure", "scatter"),
        ("note", f"Each point represents a category. For Arts, {pct(arts['rare_catalog_share'])} of training items had 1–5 reviewers. HNSW recovered {pct(arts['filtered_top10_overlap'])} of Exact’s top-10 slots for the same users and seeds after seen-item filtering."),
        ("p", f"From Patio to Arts, catalog rare share increased from {pct(patio['rare_catalog_share'])} to {pct(arts['rare_catalog_share'])}. "
              f"Overall overlap also rose, from {pct(patio['filtered_top10_overlap'])} to {pct(arts['filtered_top10_overlap'])}."),
        ("h", "Excluding previously reviewed items"),
        ("table", table),
        ("p", f"The first two numeric columns allow previously reviewed items. Comparing the last two columns, filtering seen items and returning a full top 10 raised overlap by {min(filter_gaps):.2f}–{max(filter_gaps):.2f} points for the same test users."),
        ("note", f"In Health, the final value {table[1][-1]} means HNSW recovered {int(slots['overlap_slots']):,} of {int(slots['exact_slots']):,} Exact slots (8,000 users × 10 slots × three seeds). Each individual overlap is a multiple of 10%, but the pooled rate can have fractional points."),
        ("note", f"Unfiltered test overlap differed from the original run by at most {max(repeat_gaps):.3f} percentage points. "
                 "Sources: search_validation.csv, search_settings.csv, and ef160_comparison.csv."),
    ]
