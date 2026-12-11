"""Four recommendation quality analyses using future reviews as targets."""

from math import isclose
from statistics import mean

from .data import LABELS, read_csv
from .popularity_chart import PopularityChart
from .review_evidence import gain_rows
from .review_sweep import future_hits_table


def methods_page():
    quality = {(r["category"], r["method"]): r for r in read_csv("category_quality.csv")}
    original = read_csv("all_history_results/summary.csv")
    seed_results = read_csv("all_history_results/by_seed.csv")
    source_methods = {"Exact": "exact", "ANN": "hnsw_ef160"}
    for row in original:
        cat, method = row["category"], row["method"]
        source = quality[cat, source_methods[method]]
        seeds = [r for r in seed_results if r["category"] == cat and r["method"] == method]
        if (sorted(r["seed"] for r in seeds) != ["42", "43", "44"]
                or sum(int(r["hits"]) for r in seeds) != int(source["hit_count_sum"])
                or not isclose(float(source["recall_10_all"]), float(row["recall"]))
                or not isclose(float(source["precision_10"]), float(row["precision"]))):
            raise ValueError(f"{LABELS[cat]}: the original run and quality summaries differ for {method}.")

    table = [["Category", "Exact BPR", "HNSW", "Popularity"]]
    for cat, label in LABELS.items():
        table.append([label, *[f"{float(quality[cat, method]['recall_10_all']):.5%}"
                               for method in ("exact", "hnsw_ef160", "popularity")]])
    averages = {
        (method, metric): mean(float(quality[c, method][metric]) for c in LABELS)
        for method in ("exact", "hnsw_ef160") for metric in ("precision_10", "recall_10_all")
    }
    hits = {method: sum(int(quality[c, method]["hit_count_sum"]) for c in LABELS)
            for method in ("exact", "hnsw_ef160")}
    return "Future-Review Hits by Recommender and Search Width", [
        ("h", "Recall@10 on the same test users"),
        ("p", "We returned ten unseen items to 8,000 test users per category. "
              "We divided the hits by each user’s total future-reviewed items and averaged those fractions."),
        ("table", table),
        ("note", "Each row compares mean user Recall@10. In Toys, the rates were 0.01701% for Exact, 0.01910% for HNSW, and 0.58354% for popularity. "
                 "Exact and HNSW average three seeds, with HNSW width 160. Popularity was evaluated once."),
        ("p", f"Exact had {hits['exact']} hits and HNSW had {hits['hnsw_ef160']} out of 960,000 recommendations each. "
              f"Precision@10 was {averages['exact','precision_10']:.5%} and {averages['hnsw_ef160','precision_10']:.5%}, respectively, "
              f"and mean user Recall@10 was {averages['exact','recall_10_all']:.5%} and {averages['hnsw_ef160','recall_10_all']:.5%}. "
              "Both methods’ recall fell from Toys to Patio and rose in Arts. Popularity had the highest recall in every category."),
        ("h", "Future-review hits at each HNSW search width"),
        ("table", future_hits_table()),
        ("note", "Rows are search widths and columns are categories. Health’s four hits at width 160 are the total from 8,000 users × ten slots × three seeds. "
                 "Precision@10 was 4 / 240,000 = 0.00167%, while mean user Recall@10 was 0.00833%."),
        ("p", "Hits did not always rise with width. Toys had 13 hits at width 40 and 10 at width 160. "
              "Finding more high-scoring items only adds hits when users later reviewed those items."),
    ]


def popularity_page():
    rows = sorted(read_csv("popularity.csv"), key=lambda r: float(r["rare_catalog_share"]))
    ranks = [["Category", "Training-review share of top 10", "Targets at ranks 1–10", "Targets at ranks 11–100"]]
    for row in rows:
        label = LABELS[row["category"]]
        ranks.append([label, f"{float(row['top10_share_train_reviews']):.3%}",
                      row["test_hits"], row["test_targets_rank_11_100"]])
    validation_hits = "·".join(row["validation_hits"] for row in rows)
    warm_recall = ", ".join(f"{float(row['test_macro_recall_available']):.4%}" for row in rows)
    total_hits = sum(int(row["test_hits"]) for row in rows)
    rare_targets = sum(int(row["available_rare_targets"]) for row in rows)
    if any(int(row["rare_recommendation_slots"]) for row in rows):
        raise ValueError("Rare-item inclusion in the popularity recommendations changed.")
    contrast, = read_csv("popularity_contrast.csv")
    gap, low, high = (float(contrast[key]) for key in ("estimate", "ci95_low", "ci95_high"))
    interval = f"{low:+.4f}~{high:+.4f}%p".replace("-", "−")
    percentile_gaps = ", ".join(
        f"{LABELS[row['category']]} by {-float(row['mean_percentile_score_bpr_minus_popularity']):.2f} points"
        for row in read_csv("bpr_vs_popularity.csv"))
    return "Popularity-Based Recommendation Across Rarity Levels", [
        ("p", "We ranked items by training reviewer count, breaking ties by item ID. We skipped items already reviewed by each user and returned ten. "
              "The ranking was the same for validation and test."),
        ("chart", PopularityChart.from_rows(rows)),
        ("note", "The horizontal axis is mean user Recall@10 for all future-reviewed items. Each line connects means from two disjoint cohorts. "
                 "Health (69.05% rare catalog items) had 1.2405% validation recall and 1.0235% test recall. "
                 f"Validation hits from top to bottom were {validation_hits}."),
        ("p", "Catalog rare share rises down the rows. Test markers move consistently left, whereas validation markers turn right after Toys. "
              f"For 31,689 user–category pairs with catalog targets, using only those targets as denominators gives the test order {warm_recall}."),
        ("h", "How high did future-reviewed items rank under popularity?"),
        ("table", ranks),
        ("note", "The first numeric column measures the share of training reviews held by the ten most popular items. The two final columns count unseen future targets in each popularity rank range. "
                 "In Arts, the top ten items held 0.574% of training reviews. There were 77 targets at ranks 1–10 and 478 at ranks 11–100."),
        ("p", f"Popularity found {total_hits} hits in 320,000 test recommendations. All recommended items had at least six training reviewers, "
              f"and none of the {rare_targets:,} rare catalog targets was recommended. Arts had fewer top-ten targets and more targets at ranks 11–100 than Patio."),
        ("note", f"Across the full catalog, popularity’s mean rank percentile score for reachable targets exceeded BPR’s in {percentile_gaps}."),
        ("p", f"Arts’ test recall was {-gap:.4f} percentage points lower than Patio’s. The conservative 95% interval for Arts minus Patio, {interval}, includes zero. "
              "Because user overlap is unknown, we resampled each category 30,000 times and bounded the difference with 97.5% mean intervals. "
              "There is one category per rarity band, so category factors and rarity are confounded."),
    ]


def cases_page():
    available = read_csv("category_availability.csv")
    fields = ("warm_targets", "test_targets", "both_three_seed_total", "exact_only_three_seed_total",
              "hnsw_only_three_seed_total", "both_miss_three_seed_total")
    totals = {key: sum(int(row[key]) for row in available) for key in fields}
    table = [["Category", "Reachable / all targets", "Both hit", "Exact only", "HNSW only", "Both miss"]]
    for label, row in [(LABELS[r["category"]], r) for r in available] + [("Total", totals)]:
        table.append([label, f"{int(row['warm_targets']):,} / {int(row['test_targets']):,}",
                      *[f"{int(row[k]):,}" for k in fields[2:]]])
    warm, total = totals["warm_targets"], totals["test_targets"]
    both_miss = totals["both_miss_three_seed_total"]
    diagnostics = read_csv("diagnostics.csv")
    near = sum(int(r["miss_bpr_rank_11_100"]) for r in diagnostics)
    far = sum(int(r["miss_bpr_rank_gt100"]) for r in diagnostics)
    if near + far != both_miss:
        raise ValueError("Shared miss totals differ from the rank-range counts.")
    quality = read_csv("category_quality.csv")
    def mean_recall(method, column):
        return format(mean(float(r[column]) for r in quality if r["method"] == method), ".4%")

    return "HNSW-Only Hits and Targets Both Methods Missed", [
        ("p", f"Across 32,000 test user–category pairs, there were {total:,} future-reviewed items. "
              f"Of these, {warm:,} ({warm/total:.2%}) were in the training catalog. At width 160, we compared whether each reachable target appeared "
              "in the same user’s Exact and HNSW top ten."),
        ("table", table),
        ("note", "The first two counts describe distinct user–item pairs. In Health, 16,963 of 17,539 targets were reachable. "
                 "The four right columns count reachable targets once per seed: for 16,963 × 3 Health cases, both methods hit four and missed 50,885."),
        ("h", "BPR ranks of targets both methods missed"),
        ("p", f"Among the {both_miss:,} shared misses, {near:,} ({near/both_miss:.2%}) were at Exact ranks 11–100 and "
              f"{far:,} ({far/both_miss:.2%}) were below rank 100. For most items the BPR score was too low to reach the top ten even in exhaustive search."),
        ("p", "Restricting the cohort to users with one or more reachable targets, and counting only those targets in the denominator, changed mean user Recall@10 "
              f"from {mean_recall('exact','recall_10_all')} to {mean_recall('exact','recall_10_warm')} for Exact and "
              f"from {mean_recall('hnsw_ef160','recall_10_all')} to {mean_recall('hnsw_ef160','recall_10_warm')} for HNSW. "
              "We weight all four category means equally."),
        ("h", "Ranks of the three HNSW-only hits"),
        ("table", [["Category / seed", "Exact rank of omitted item", "Target Exact rank", "Target HNSW rank"], *gain_rows()]),
        ("note", "Each row is one extra hit in a category and seed. In Toys at seed 42, HNSW omitted Exact’s seventh-ranked item "
                 "and returned an Exact rank-11 target at HNSW rank 10."),
        ("p", "In Patio, the sixth item dropped out and a target from rank 11 entered. In Arts, the tenth item dropped out and a target from rank 12 entered. The targets scored below the original tenth item in all three cases. "
              "At width 480 those extra hits disappeared, and the future-review hits matched for both methods across users and seeds."),
    ]


def history_page():
    effects = {(r["category"], r["metric"]): r for r in read_csv("history_effects.csv") if r["split"] == "test"}
    rows = read_csv("history_arms.csv")
    table = [["Category", "Users", "First five", "Full history", "Score difference [95% CI]"]]
    for row in rows:
        delta = effects[row["category"], "rank_score"]
        estimate, low, high = (float(delta[k]) for k in ("estimate", "ci95_low", "ci95_high"))
        table.append([LABELS[row["category"]], f"{int(row['users']):,}", f"{float(row['first5_rank_score']):.2f}",
                      f"{float(row['full_rank_score']):.2f}", f"{estimate:+.3f} [{low:+.3f}, {high:+.3f}]"])
    rank = effects["Equal_category_mean", "rank_score"]
    recall = effects["Equal_category_mean", "recall"]
    first, full = (round(3 * sum(float(row[arm + "_hit_count"]) for row in rows)) for arm in ("first5", "full"))
    users = sum(int(row["users"]) for row in rows)
    medians = {r["category"]:float(r["median_history"]) for r in read_csv("all_history_results/splits.csv")
               if r["split"] == "test"}
    if set(medians) != set(LABELS):
        raise ValueError("Check the categories in the user-history medians.")
    median_text = (f"{next(iter(medians.values())):g} items in every category" if len(set(medians.values())) == 1 else
                   ", ".join(f"{label}: {medians[cat]:g} items" for cat, label in LABELS.items()))
    pilot = {r["category"]: float(r["recall"]) for r in read_csv("pilot_exact.csv")}
    if set(pilot) != set(LABELS):
        raise ValueError("The pilot experiment categories differ.")
    return "Does a Longer History Raise the Rank of Future Targets?", [
        ("h", "First five reviews versus full past history"),
        ("p", f"We compared {users:,} user–category pairs with at least six past products. Both conditions used the same user targets, item vectors, candidate lists, "
              "and seen-item exclusions. After training item vectors without evaluation users, we took 50 updates to each user vector using either the first five products or the full history."),
        ("table", table),
        ("note", "Each row compares the same users within a category. For 1,265 Health users the mean rank score rose by 0.350 points, from 87.97 to 88.32. "
                 "A reachable target at rank one scores 100 and the last rank scores zero. Brackets show a 95% interval for the difference. "
                 "We averaged each user’s three seed differences and used 2,000 user-level bootstrap samples."),
        ("p", f"With equal category weights, the full-history score was {float(rank['estimate']):.3f} points higher "
              f"(95% interval {float(rank['ci95_low']):.3f}–{float(rank['ci95_high']):.3f} points). "
              f"Pooled over three seeds, top-ten hits rose from {first} to {full}. Recall@10 over all targets rose "
              f"by {100*float(recall['estimate']):.4f} percentage points (95% interval {100*float(recall['ci95_low']):+.4f} to {100*float(recall['ci95_high']):+.4f})."),
        ("h", "Pilot results and the full test population"),
        ("p", f"The separate pilot trained on the first five products of users who reviewed at least seven. Exact Recall@10 was {mean(pilot.values()):.5%}. "
              "Evaluation users and prediction times differed in the pilot. In the table, the same users and future products are held fixed and only history length varies."),
        ("p", f"In the main test, the median history was {median_text}. The history effect need not generalize to all users. "
              "A higher-ranked target contributes to Recall@10 only if it reaches the top ten."),
    ]
