"""Aggregate HNSW results by training reviewer count."""
from statistics import mean

from .data import LABELS, read_csv


def links_per_slot(rows, kind):
    return sum(int(r[kind + "_incoming_sum"]) for r in rows) / sum(int(r[kind + "_slots"]) for r in rows)


def gain_rows():
    """Case/seed, omitted Exact item's rank, true target's Exact and HNSW ranks."""
    common = [r for r in read_csv("ef_unseen_summary.csv") if r["efSearch"] == "480"]
    if ({r["category"] for r in common} != set(LABELS) or len(common) != len(LABELS)
            or any(int(r[k]) for r in common for k in ("only_hnsw", "only_exact"))):
        raise ValueError("Updated fixed-breadth audit requires revisiting the hit comparison")
    rows = read_csv("hnsw_only_cases.csv")
    result = []
    for r in rows:
        if (r["tied_at_exact_cutoff"] != "False" or int(r["ef480_hnsw_slot"]) != 0 or r["ef480_missing_exact_ranks"]):
            raise ValueError("Updated case audit requires revisiting the interpretation")
        result.append([r["category"].split("_")[0] + " / " + r["seed"],
                       r["legacy_ef160_missing_exact_ranks"], r["exact_filtered_rank"],
                       r["legacy_ef160_hnsw_slot"]])
    return result


def graph_page():
    measurements = read_csv("hnsw_indegree.csv")
    bands = ("1-5", "6+")
    seeds = ("42", "43", "44")
    keyed = {(r["category"], r["seed"], r["reviewers"]):r for r in measurements}
    if len(measurements) != len(LABELS)*len(seeds)*len(bands) or set(keyed) != {
            (c, s, b) for c in LABELS for s in seeds for b in bands}:
        raise ValueError("Incoming-degree summaries are missing or duplicated.")
    graph_table, catalog = [], {b:[] for b in bands}
    for cat in LABELS:
        row = [LABELS[cat]]
        for b in bands:
            group = [keyed[cat,s,b] for s in seeds]
            row.append(f"{links_per_slot(group,'all'):,.2f}")
            catalog[b].append(mean(float(r["group_catalog_mean_in"]) for r in group))
        graph_table.append(row)
    by_band = {b:[r for r in measurements if r["reviewers"] == b] for b in bands}
    rare, common = (by_band[b] for b in bands)
    graph_low = sum(links_per_slot([keyed[c,s,bands[0]]],"all") < links_per_slot([keyed[c,s,bands[1]]],"all")
                    for c in LABELS for s in seeds)
    reversed_catalog = sum(float(keyed[c,s,bands[0]]["group_catalog_mean_in"]) > float(keyed[c,s,bands[1]]["group_catalog_mean_in"])
                           for c in LABELS for s in seeds)
    recovered_higher = sum(links_per_slot([r],"recovered") > links_per_slot([r],"missed") for r in measurements)
    return "Graph Edges and Item Recovery", [
        ("h", "Incoming edges to Exact recommendations"),
        ("p", "We counted the other items that list each product as a neighbor at HNSW level 0. "
              f"Weighting by an item’s appearances in the Exact top 10, rare items averaged {links_per_slot(rare,'all'):,.2f} incoming edges and items with 6+ reviewers averaged "
              f"{links_per_slot(common,'all'):,.2f}. Rare items had a lower mean in {graph_low} category–seed pairs."),
        ("table", [["Category", "1–5 reviewers", "6+ reviewers"], *graph_table]),
        ("note", f"Rows are categories and the two numeric columns group Exact slots by training reviewer count. In Health the means were {graph_table[0][1]} (1–5) and {graph_table[0][2]} (6+). An item can list at most 64 outgoing neighbors, while incoming edges have no such bound."),
        ("p", f"Counting each catalog item once instead gave rare products a higher mean degree in {reversed_catalog} pairs. "
              f"Category means were {min(catalog['1-5']):.2f}–{max(catalog['1-5']):.2f} for rare items and {min(catalog['6+']):.2f}–{max(catalog['6+']):.2f} for items with 6+ reviewers."),
        ("h", "Recovered and missed slots within each product group"),
        ("table", [["Exact recommendation slots", "1–5 reviewers", "6+ reviewers"],
                   ["Recovered by HNSW", f"{links_per_slot(rare,'recovered'):,.2f}", f"{links_per_slot(common,'recovered'):,.2f}"],
                   ["Missed by HNSW", f"{links_per_slot(rare,'missed'):,.2f}", f"{links_per_slot(common,'missed'):,.2f}"]]),
        ("note", f"The rows distinguish recovered from missed slots. Read down a column to compare within a group. Pooled over four categories and three seeds, rare recommendation slots had {links_per_slot(rare,'recovered'):,.2f} incoming edges when recovered and {links_per_slot(rare,'missed'):,.2f} when missed."),
        ("p", f"Recovered items had higher mean incoming degree in all {recovered_higher} category–seed–group combinations. "
               "Section 2.4 compares items at similar degree. Section 2.5 reruns each query while masking target edges and checks whether the target was scored."),
    ]
