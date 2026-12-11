"""Category-level results and the integrated report text."""
from math import isclose

from .data import LABELS, link_findings, read_csv
from .link_study import DOI as LIU_MDM_DOI
from .recovery_chart import RecoveryChart


def rates():
    metrics = {r["category"]:r for r in read_csv("ef160_comparison.csv")}
    degrees = {r["category"]:r for r in read_csv("ef160_recovery_by_degree.csv") if r["protocol"]=="filtered"}
    data = []
    for c, name in LABELS.items():
        m, d = metrics[c], degrees[c]
        n1, n2 = (int(d[k]) for k in ("rare_exact_slots", "nonrare_exact_slots"))
        h1, h2 = (int(d[k]) for k in ("rare_recovered", "nonrare_recovered"))
        assert n1+n2 == 240000 and isclose((h1+h2)/(n1+n2), float(m["filtered_top10_overlap"]))
        assert isclose(n1/(n1+n2),float(m["rare_share_of_exact_top10"]))
        data.append(dict(name=name, catalog=float(m["rare_catalog_share"]), weight=n1/(n1+n2),
                         rare=h1/n1, other=h2/n2, overlap=(h1+h2)/(n1+n2), n1=n1,n2=n2,h1=h1,h2=h2,
                         times=m))
    return data


def questions_page():
    return "Research Questions and Evaluation Metrics", [
        ("p", "Does HNSW recover less of the Exact top 10 in categories with more rare items? This was the starting question of the progress report. Rare items have 1–5 training reviewers. We separately evaluate recommendations against future reviews."),
        ("h", "What does each method recommend?"),
        ("p", "BPR learns a personalized ranking that gives higher scores to items a user has seen. Exact scores all candidates. HNSW explores a graph using the same user and item vectors and item biases. Both return ten items. Popularity ranks items by training reviewer count."),
        ("h", "Three ways to evaluate a top-10 list"),
        ("table", [["Metric", "Numerator", "Denominator"],
                   ["Top-10 overlap", "Items in both lists", "Ten Exact recommendations"],
                   ["Recovery by item group", "Slots HNSW also found in the group", "Exact slots in the group"],
                   ["Recommendation Recall@10", "Future-reviewed items in the list", "All future-reviewed items for the user"]]),
        ("note", "Each row is a metric. The numerator counts matches; the denominator defines what can count. Recall@10 averages user-level fractions and includes future items absent from training in the denominator."),
        ("p", "For example, overlap is 90% when HNSW returns nine of Exact’s ten items. If HNSW recovers one of two rare Exact items, rare recovery is 50%. If neither of two future-reviewed items appears in the recommended list, the user’s Recall@10 is 0%."),
        ("h", "Between-category and within-category comparisons"),
        ("p", "Across categories, we compare overlap and future-review prediction by rare share. Within each category, we compare recovery for the two product groups selected by Exact. We also mask edges into a target product and track whether HNSW reaches it."),
        ("note", "Query latency is milliseconds to return ten items for one user. We report the median and 95th percentile (p95)."),
    ]


def recovery_page(data):
    thresholds = read_csv("reviewer_degree_thresholds.csv")
    pooled = [r for r in thresholds if r["seed"] == "pooled"]
    main = {r["category"]:r for r in pooled if r["cutoff"] == "5"}
    table = [["Category", "Rare Exact slots", "Recovery gap (pp)", "95% CI for gap (pp)"]]
    for category, row in zip(LABELS, data):
        r = main[category]
        gap, low, high = (-100*float(r[k]) for k in ("lower_minus_higher","ci95_high","ci95_low"))
        table.append([row["name"], f"{row['weight']:.2%}",
                      f"{gap:.2f}", f"{low:.2f}~{high:.2f}"])

    detail = {(r["category"],r["reviewers"]):float(r["recovery"])
              for r in read_csv("reviewer_degree_detail.csv") if r["seed"]=="pooled"}
    high_degree = [detail[c,"21+"] for c in LABELS]
    by_seed = [r for r in thresholds if r["seed"] in ("42","43","44")]
    if len(by_seed) != 48 or any(float(r[k]) >= 0 for r in by_seed for k in ("lower_minus_higher","equal_rank_lower_minus_higher")):
        raise ValueError("Check recovery results by reviewer threshold.")
    rank_change = max(abs(float(r["lower_minus_higher"])-float(r["equal_rank_lower_minus_higher"])) for r in pooled)*100
    health, _, patio, arts = data
    expected = arts["weight"]*patio["rare"] + (1-arts["weight"])*patio["other"]
    return "HNSW Recovery by Training Reviewer Count", [
        ("p", "At width 160, we separated each category’s 240,000 unseen Exact slots (8,000 users × 10 × three seeds) by training reviewer count. We counted an item as recovered when it also appeared in the same user and seed’s HNSW top 10."),
        ("chart", RecoveryChart(data)),
        ("note", f"Rows are categories. The horizontal axis gives the share of each group’s Exact slots that HNSW recovered. In Health, the hollow circle gives the 1–5 group at {health['rare']:.2%} ({health['h1']:,}/{health['n1']:,}); the diamond gives the 6+ group at {health['other']:.2%} ({health['h2']:,}/{health['n2']:,})."),
        ("table", table),
        ("note", f"In Health, {health['weight']:.2%} of Exact slots were rare. The gap between the markers (6+ minus 1–5 reviewers) was {table[1][2]} percentage points. Per-category 95% confidence intervals cluster each user’s slots and seeds, without a multiple-comparison adjustment."),
        ("h", "Why does Arts have higher overall overlap than Patio?"),
        ("p", f"Overall overlap is the mean recovery weighted by each group’s share in Exact. In Arts, the rare share was {arts['catalog']:.2%} of the catalog and {arts['weight']:.2%} of Exact slots. Applying Patio’s group rates to this mix gives {expected:.2%}. Arts recovered both groups at higher rates, giving {arts['overlap']:.2%}."),
        ("h", "Reviewer threshold and Exact-rank checks"),
        ("p", f"At thresholds of 1, 3, 5, or 10 reviewers, items at or below the threshold had lower recovery in all {len(by_seed)} comparisons (four categories × three seeds × four thresholds). Equal weighting across Exact ranks 1–10 preserved the direction and changed the pooled gaps by at most {rank_change:.2f} percentage points."),
        ("p", f"Recovery for items with 21+ reviewers ranged from {min(high_degree):.2%} to {max(high_degree):.2%} across categories. In Health, recovery was {detail['Health_and_Household','1']:.2%} at one reviewer and {detail['Health_and_Household','3']:.2%} at three. These results give limited evidence for a monotonic increase or a discontinuity at five reviewers."),
    ]


def latency_page(data, repeat_blocks):
    table=[["Category","Exact p50","Exact p95","HNSW p50","HNSW p95","Popularity p50","Popularity p95","Exact/HNSW p95"]]
    for row in data:
        t=row["times"]
        times=[float(t[f"{name}_{q}_ms"]) for name in ("exact","hnsw","popularity") for q in ("p50","p95")]
        table.append([row["name"],*[f"{v:.3f}" for v in times],f"{times[1]/times[3]:.2f}×"])
    return ("Latency by Method Across All Test Users",[
        ("p","We timed returning ten unseen items to one user across 8,000 test users per category. HNSW used width 160 in all four categories."),
        ("h","Median and 95th-percentile query latency (ms)"),
        ("table",table),
        ("p",f"Each row is a category. p50 is the median; p95 is the time by which about 95 in 100 queries finish. Health’s p95 was {table[1][2]} ms for Exact and {table[1][4]} ms for HNSW. The last column is their ratio."),
        ("note","Timing covers filtering previously reviewed items from in-memory candidates and returning ten items. Four categories ran concurrently, with one thread per job on an AMD EPYC 7502. Popularity was measured separately on the same node. HNSW build time (95–118 seconds, median of three seeds by category) is excluded."),
        *repeat_blocks,
    ])


def discussion(data):
    health, _, patio, arts = data
    link = link_findings()
    reach = (f"all {link['lost']:,} slots" if link["lost"] == link["unvisited_losses"]
             else f"{link['unvisited_losses']:,} of the {link['lost']:,} slots")
    return "Conclusions and Scope by Research Question", [
        ("h", "Did overall overlap fall as catalog rarity rose?"),
        ("p", f"The four categories show no such ordering. In Health, {health['catalog']:.2%} of training items were rare but occupied {health['weight']:.2%} of the Exact top 10. Recovery was {health['rare']:.2%} for rare slots and {health['other']:.2%} for other slots, giving {health['overlap']:.2%} overall. Arts had the highest rare share and exceeded Patio’s overlap by {100*(arts['overlap']-patio['overlap']):.2f} percentage points."),
        ("h", "Which items were lost, and what role did graph edges play?"),
        ("p", f"HNSW recovered fewer rare Exact items within every category. For comparable slots within the same category, seed, and Exact rank, adjusting for incoming edge count narrowed the mean group gap from {link['obs_before_pp']:.2f} to {link['obs_after_pp']:.2f} percentage points."),
        ("p", f"Compared with masking the same number of other edges, masking target edges reduced recovery by {link['rare_loss_pp']:.2f} points for rare items and {link['nonrare_loss_pp']:.2f} points for items with 6+ reviewers. HNSW never scored the target on {reach} newly missed. The effect applies to the 12 tested graphs and masking conditions. A separate design is needed to estimate the effect of reviewer count itself."),
        ("h", "Prediction of future reviews"),
        ("p", "At search width 160, HNSW included all 36 Exact hits and added three. Among catalog items both methods missed, 99.77% ranked below the BPR top 100. High Exact agreement alone offered limited scope for improving future-review prediction on this data."),
        ("p", "Popularity achieved the highest test Recall@10 in all four categories, falling as rare share increased. In the separate validation set it rose after Toys. With one category per rarity band, other category differences can also explain the pattern."),
        ("h", "Search latency"),
        ("p", "HNSW p95 at width 160 was lower than Exact in every full test category. In a balanced-order sample, HNSW p95 increased with width in every category. The time estimates reflect the measured CPU, concurrent load, and query protocol."),
    ]


def appendix():
    audit = read_csv("baseline_reconciliation.csv")
    cases = {(row["category"], int(row["seed"])) for row in audit}
    if (len(audit) != 12 or cases != {(cat, seed) for cat in LABELS for seed in (42, 43, 44)}
            or any(not isclose(float(row["archived_" + key]), float(row["observed_" + key]), abs_tol=1e-12)
                   for row in audit for key in ("hits", "precision", "macro_recall"))):
        raise ValueError("Check seed-level comparisons of the original and reconstructed Exact runs.")
    return ("Reproducibility, Team Roles, and References", [
        ("h","Experiment data"),
        ("p",f"The data folder contains search overlap, popularity validation and test results, and latencies. Original and reconstructed Exact matched on hits, Precision@10, and mean user Recall@10 for all {len(audit)} category and seed combinations (baseline_reconciliation.csv)."),
        ("p","The results for incoming-degree comparisons, edge masking, and visit tracing are under data/link_study. Run build_reports.py at the repository root to build both PDFs. See experiments/README.md for commands to run follow-ups on the original graphs."),
        ("h","Team contributions and AI tool use"),
        ("table",[["Student ID","Name","Contribution"],["2026-27684","",""],["2026-33438","",""],["2025-26640","",""]]),
        ("note","Each row is a team member. Add the name and contribution next to the student ID."),
        ("note","OpenAI Codex supported aggregation code, verification of saved rankings and metrics, group recovery and latency analysis, manuscript drafting, and typesetting."),
        ("h","Data and method references"),
        ("link",("McAuley Lab. Amazon Reviews 2023: official data and split documentation.","https://amazon-reviews-2023.github.io/")),
        ("link",("Rendle et al. BPR: Bayesian Personalized Ranking from Implicit Feedback. UAI, 2009.","https://proceedings.mlr.press/r7/rendle09a.html")),
        ("link",("Malkov & Yashunin. Efficient and Robust Approximate Nearest Neighbor Search Using Hierarchical Navigable Small World Graphs.","https://arxiv.org/abs/1603.09320")),
        ("link",("Liu et al. Optimizing Graph-based Approximate Nearest Neighbor Search: Stronger and Smarter. IEEE MDM, 2022, 179–184.",LIU_MDM_DOI)),
    ])
