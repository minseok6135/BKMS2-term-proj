"""Aggregate recomputed recommendations and per-user held-out items in the units of the reference CSVs."""
import argparse
import csv
import json
import math
import os
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean
from tempfile import NamedTemporaryFile

import numpy as np

from search import CATEGORIES, GRID, K, SEEDS, overlap, sha256, valid
from cutoff import missing_ranks, rank_in_list


def check(condition, message):
    if not condition:
        raise ValueError(message)


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def write_csv(path, rows, *, fields=None):
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(mode="w", dir=path.parent, encoding="utf-8", newline="", delete=False) as stream:
        temporary = Path(stream.name)
        try:
            writer = csv.DictWriter(stream, fieldnames=fields or list(rows[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
        except BaseException:
            temporary.unlink(missing_ok=True)
            raise
    os.replace(temporary, path)


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def same(a, b):
    try:
        return math.isclose(float(a), float(b), abs_tol=1e-12, rel_tol=1e-10)
    except (TypeError, ValueError):
        return str(a) == str(b)


def load_panel(folder, split):
    for name in ("cohort.npz", "items.i32"):
        check(sha256(folder / name) == split["split_sha256"][name], f"Split checksum mismatch: {name}")
    nval, ntest = (int(split[key]["users"]) for key in ("validation", "test"))
    check((nval, ntest) == (2000, 8000), "Validation and test user counts differ from the original experiment.")
    with np.load(folder / "cohort.npz", allow_pickle=False) as cohort:
        offsets = cohort["future_offsets"]
        seen_offsets = cohort["seen_offsets"]
        targets = cohort["targets"][offsets[nval]:]
        lengths = np.diff(offsets[nval:])
        seen = np.split(cohort["seen_items"], seen_offsets[1:-1])[nval:]
        check(len(np.unique(cohort["users"])) == len(cohort["users"]) == nval + ntest
              and len(lengths) == len(seen) == ntest and np.all(lengths > 0), "User panel mismatch")
    degree = np.bincount(np.memmap(folder / "items.i32", mode="r", dtype=np.int32), minlength=split["train_items"])
    check(len(degree) == split["train_items"] and np.all(degree > 0)
          and degree.sum() == split["train_interactions"], "Invalid training reviewer counts")
    check(np.all(targets < len(degree)) and lengths.sum() == len(targets), "Invalid range for held-out items")
    return nval, lengths, seen, targets, degree


def ranking_metrics(hits, user_index, lengths, warm_counts):
    counts = np.bincount(user_index[hits], minlength=len(lengths))
    available = warm_counts > 0
    return dict(hits=int(counts.sum()), precision_10=float(counts.mean() / K),
                recall_10_all=float(np.mean(counts / lengths)),
                recall_10_warm=float(np.mean(counts[available] / warm_counts[available])))


def filtered(top, seen, catalog):
    valid(top, catalog)
    check(len(top) == len(seen) and all(not np.isin(row, past).any() for row, past in zip(top, seen)),
          "The lists do not match the test panel or contain items from the user history.")


def target_hits(top, targets, user_index):
    return np.any(top[user_index] == targets[:, None], axis=1)


def validate_case_row(row, exact, hnsw, target, eligible_items):
    slot = rank_in_list(hnsw, target)
    check(slot > 0 and target not in exact and slot == int(row["legacy_ef160_hnsw_slot"])
          and missing_ranks(exact, hnsw) == row["legacy_ef160_missing_exact_ranks"],
          "Extra hits in the width-160 lists do not match the case records.")
    check(1 <= int(row["exact_filtered_rank"]) <= eligible_items,
          "A recomputed rank for an extra hit is outside the candidate set.")


def paired_ranks(category, seed_deltas, denominators):
    delta = np.mean(seed_deltas, axis=0)
    scores = -100 * delta / denominators
    rng = np.random.default_rng(20261203)
    averages = []
    for _ in range(40):
        picks = rng.integers(0, len(scores), size=(50, len(scores)))
        averages.extend(scores[picks].mean(axis=1))
    lo, hi = np.quantile(averages, [.025, .975])
    return dict(category=category, warm_users=len(scores), mean_raw_rank_bpr_minus_popularity=delta.mean(),
                mean_percentile_score_bpr_minus_popularity=scores.mean(), ci95_low=lo, ci95_high=hi,
                bootstrap_replicates=len(averages))


def rank_audit(path, targets, user_index, degree, warm_counts, exact_hit, ann_hit, pop_hit):
    with np.load(path, allow_pickle=False) as ranks:
        bpr = ranks["bpr_rank"]
        pop = ranks["popularity_rank"]
        train_degree = ranks["degree"]
    warm = targets >= 0
    check(bpr.shape == pop.shape == targets.shape and np.array_equal(bpr > 0, warm)
          and np.array_equal(pop > 0, warm) and np.array_equal(train_degree[warm], degree[targets[warm]])
          and np.array_equal(pop_hit, warm & (pop <= K)), f"Held-out ranks, popularity ranks, or reviewer counts do not match: {path}")
    miss = warm & ~exact_hit & ~ann_hit
    nle = int((miss & (bpr <= 10)).sum())
    n100 = int((miss & (bpr > 10) & (bpr <= 100)).sum())
    counts = dict(warm_targets=int(warm.sum()), shared_misses=int(miss.sum()),
                  miss_bpr_rank_11_100=n100, miss_bpr_rank_gt100=int((miss & (bpr > 100)).sum()),
                  miss_bpr_rank_le10=nle,
                  exact_rank_cutoff_disagreements=int(np.count_nonzero(exact_hit != (warm & (bpr <= 10)))))
    keep = warm_counts > 0
    sums = np.bincount(user_index[warm], weights=bpr[warm].astype(float)-pop[warm], minlength=len(warm_counts))
    return counts, sums[keep] / warm_counts[keep]


def sweep_rows(source, cat, seed, count, exact_hit, ann_hit, recovered):
    rows = read_csv(source)
    check(sorted(int(r["efSearch"]) for r in rows) == list(GRID), "Missing or duplicate search-width rows")
    for r in rows:
        check(r["category"] == cat and int(r["seed"]) == seed and int(r["users"]) == count
              and int(r["exact_slots"]) == count * K and int(r["exact_hits"]) == int(exact_hit.sum())
              and same(r["overlap"], int(r["overlap_slots"]) / (count*K))
              and int(r["hnsw_hits"])-int(r["exact_hits"]) == int(r["only_hnsw"])-int(r["only_exact"]),
              f"Search-width denominator or hit count mismatch: {cat}/{seed}/{r['efSearch']}")
        if int(r["efSearch"]) == 160:
            check(int(r["overlap_slots"]) == recovered.sum() and int(r["hnsw_hits"]) == ann_hit.sum()
                  and int(r["only_hnsw"]) == np.count_nonzero(ann_hit & ~exact_hit)
                  and int(r["only_exact"]) == np.count_nonzero(exact_hit & ~ann_hit)
                  and r["archived_list_verified"] == "True", f"Failed to match the shared width-160 lists: {cat}/{seed}")
    return rows


def aggregate_category(args, cat, tables):
    src = args.work / cat
    split = read_json(src / "split.json")
    check(split["category"] == cat and split["history_policy"] == "all", "Invalid split")
    nval, lengths, seen, targets, degree = load_panel(src, split)
    n = len(lengths)
    user_index = np.repeat(np.arange(n), lengths)
    warm = targets >= 0
    warm_counts = np.bincount(user_index[warm], minlength=n)
    keep = warm_counts > 0
    order = np.lexsort((np.arange(len(degree)), -degree))
    popular_lists = []
    for past in seen:
        head = order[:K + len(past)]
        popular_lists.append(head[~np.isin(head, past)][:K])
    pop = np.stack(popular_lists)
    pop_hit = target_hits(pop, targets, user_index)
    rare_share = np.mean(degree <= 5)
    check(same(rare_share, split["train_item_degree_le5_ratio"]), "Mismatch in the share of rare items in training")
    tables["all_history_results/splits"].append(dict(category=cat, split="test", train_items=len(degree),
                                                     train_item_degree_le5_ratio=rare_share, median_history=float(np.median([len(past) for past in seen]))))
    qualities = defaultdict(list)
    qualities["popularity"].append(ranking_metrics(pop_hit, user_index, lengths, warm_counts))
    cells = np.zeros(4, dtype=int)
    chosen, recovered, rank_deltas, sweep = [], [], [], []
    vraw, traw, timed_recall, timed_hits = [], [], [], []
    samples = {"exact": [], "160": []}
    for seed in SEEDS:
        case = args.results / "search" / cat / str(seed)
        ev = read_json(src / str(seed) / "evaluation.json")
        bench = read_json(case / "benchmark.json")
        truth_hash = split["split_sha256"]["cohort.npz"]
        check(bench["category"] == ev["category"] == cat and bench["seed"] == ev["seed"] == seed
              and bench["cohort_sha256"] == ev["cohort_sha256"] == truth_hash
              and ev["split_sha256"] == sha256(src / "split.json")
              and ev["rankings_sha256"] == sha256(src / str(seed) / "rankings.npz")
              and bench["model_sha256"] == ev["model_sha256"], "Seed, panel, trained model, or recommendation list mismatch")
        with np.load(src / str(seed) / "rankings.npz", allow_pickle=False) as a:
            original = a["exact"][nval:]
        with np.load(case / "legacy.npz", allow_pickle=False) as a:
            hnsw = a["ef_160"][nval:]
            raw_reference = a["raw_exact"]
            reviewed_raw = a["raw_160"]
            vraw.append(overlap(reviewed_raw[:nval], raw_reference[:nval]))
            legacy_raw = overlap(reviewed_raw[nval:], raw_reference[nval:])
        with np.load(case / "test_rankings.npz", allow_pickle=False) as a:
            ex, ann = a["filtered_exact"], a["filtered_160"]
            traw.append(overlap(a["raw_160"], raw_reference[nval:]))
        for t in (original, hnsw, ex, ann):
            filtered(t, seen, len(degree))
        exact_hit, ann_hit, ex_hit, timed_hit = (target_hits(t, targets, user_index) for t in (original, hnsw, ex, ann))
        for method, flag in (("exact", exact_hit), ("hnsw_ef160", ann_hit)):
            stats = ranking_metrics(flag, user_index, lengths, warm_counts)
            qualities[method].append(stats)
            if method == "exact" and args.baseline is not None:
                reference = args.baseline[cat, seed]
                for column, metric in (("hits", "hits"), ("precision", "precision_10"),
                                       ("macro_recall", "recall_10_all")):
                    check(same(reference["observed_" + column], stats[metric]),
                          f"Recomputed Exact measurements differ from the reference record: {cat}/{seed}/{column}")
            tables["all_history_results/by_seed"].append(dict(category=cat, method="Exact" if method=="exact" else "ANN",
                                                               seed=seed, hits=stats["hits"]))
        masks = (exact_hit & ann_hit, exact_hit & ~ann_hit, ann_hit & ~exact_hit, warm & ~exact_hit & ~ann_hit)
        cells += [int(mask.sum()) for mask in masks]
        if args.case_rows is not None:
            reported = [r for r in args.case_rows if r["category"] == cat and int(r["seed"]) == seed]
            only = np.flatnonzero(ann_hit & ~exact_hit)
            check(len(only)==len(reported), "Width-160 extra hit counts differ from the case audit.")
            for index, r in zip(only, reported):
                u, item = user_index[index], targets[index]
                validate_case_row(r, original[u], hnsw[u], item, len(degree)-len(seen[u]))
                tables["hnsw_only_cases"].append(r)
        chosen.append(ex)
        found = (ex[:, :, None] == ann[:, None, :]).any(axis=2)
        recovered.append(found)
        ht = ranking_metrics(timed_hit, user_index, lengths, warm_counts)
        timed_recall.append(ht["recall_10_all"])
        timed_hits.append(ht["hits"])
        sweep_source = (args.sweep_dir / f"{cat}_{seed}.csv") if args.sweep_dir else case / "sweep.csv"
        srows = sweep_rows(sweep_source, cat, seed, n, ex_hit, timed_hit, found)
        check(same(next(r["hnsw_macro_recall"] for r in srows if r["efSearch"]=="160"), ht["recall_10_all"]),
              "Per-user mean recall differs at width 160")
        sweep.extend(srows)
        if not args.skip_raw_grid:
            raw = read_csv(case / "raw_overlap.csv")
            check(sorted(int(r["efSearch"]) for r in raw)==list(GRID)
                  and all(r["category"] == cat and int(r["seed"]) == seed and int(r["test_users"]) == n
                          and int(r["validation_users"]) == nval for r in raw), "Search-width table mismatch when prior reviews are included")
            check(same(next(r["validation_ann_recall"] for r in raw if r["efSearch"]=="160"), vraw[-1]),
                  "Raw agreement mismatch on the validation set")
            check(same(next(r["test_ann_recall"] for r in raw if r["efSearch"]=="160"), legacy_raw),
                  "Test agreement mismatch under the original width-160 protocol including prior reviews")
            for r in raw:
                if int(r["efSearch"]) <= 160:
                    tables["all_history_results/search_overlap"].append({k:r[k] for k in ("category","seed","efSearch","test_ann_recall")})
        with np.load(case / "test_timings_ns.npz", allow_pickle=False) as a:
            times = {arm:a[f"filtered_{arm}"] for arm in samples}
        for arm, values in times.items():
            check(values.shape == (3,n) and np.all(values>0), "Invalid query-time array by trial")
            samples[arm].append(values)
        for rep in range(3):
            exact_q, hnsw_q = (np.percentile(times[m][rep], [50,95]) for m in ("exact", "160"))
            tables["timing_robustness"].append(dict(category=cat,protocol="filtered",fixed_ef=160,model_seed=seed,
                test_pass=rep+1,protocol_order="all",measured_queries=n,fixed_p50_speedup_vs_exact=exact_q[0]/hnsw_q[0],
                fixed_p95_speedup_vs_exact=exact_q[1]/hnsw_q[1]))
        if args.with_ranks:
            rank_counts, delta = rank_audit(args.results/"ranking"/cat/str(seed)/"ranks.npz",
                        targets, user_index, degree, warm_counts, exact_hit, ann_hit, pop_hit)
            rank_deltas.append(delta)
            diagnostic = dict(category=cat,seed=seed,**rank_counts,hnsw_build_seconds=bench["hnsw_build_seconds"],
                              flat_add_seconds=bench["flat_add_seconds"])
            tables["diagnostics"].append({k:diagnostic[k] for k in ("category","seed","warm_targets","shared_misses",
                       "miss_bpr_rank_11_100","miss_bpr_rank_gt100","hnsw_build_seconds","flat_add_seconds",
                       "miss_bpr_rank_le10","exact_rank_cutoff_disagreements")})

    if args.with_ranks:
        denoms = len(degree)-np.array([len(s) for s in seen])[keep]-1
        tables["bpr_vs_popularity"].append(paired_ranks(cat, rank_deltas, denoms))
    d = degree[np.stack(chosen)]
    recovered = np.stack(recovered)
    rare = d <= 5
    small, large = int(rare.sum()), int((~rare).sum())
    rh, lh = int((recovered & rare).sum()), int((recovered & ~rare).sum())
    tables["ef160_recovery_by_degree"].append(dict(category=cat, protocol="filtered", seeds="42/43/44",
        rare_exact_slots=small, rare_recovered=rh, nonrare_exact_slots=large, nonrare_recovered=lh,
        overlap=recovered.mean(), rare_recovery=rh/small, nonrare_recovery=lh/large))
    # This function groups by user across all ten ranks and the three model seeds.
    from reviewer_degree import summarize
    fine, thresholds, _ = summarize(cat, degree, np.stack(chosen), recovered)
    displayed = ("1", "3", "21+") if cat == "Health_and_Household" else ("21+",)
    for row in fine:
        if row["seed"] == "pooled" and row["reviewers"] in displayed:
            tables["reviewer_degree_detail"].append({k:row[k] for k in
                    ("category","seed","reviewers","exact_slots","recovered_slots","recovery")})
    tables["reviewer_degree_thresholds"].extend(thresholds)
    check(cells.sum() == len(SEEDS)*warm.sum(), "Invalid four-way partition of retrieval outcomes for eligible held-out items")
    tables["category_availability"].append(dict(category=cat,test_users=n,test_targets=len(targets),
        warm_targets=int(warm.sum()),warm_target_share=warm.mean(),warm_users=int(keep.sum()),no_warm_users=int((~keep).sum()),
        **{k+"_three_seed_total":int(v) for k,v in zip(("both","exact_only","hnsw_only","both_miss"),cells)}))
    for method in ("exact","hnsw_ef160","popularity"):
        q = qualities[method]
        tables["category_quality"].append(dict(category=cat,method=method,distinct_rankings=len(q),
            hit_count_sum=sum(r["hits"] for r in q),hits_per_ranking=mean(r["hits"] for r in q),
            **{k:mean(r[k] for r in q) for k in ("precision_10","recall_10_all","recall_10_warm")}))
        if method != "popularity":
            tables["all_history_results/summary"].append(dict(category=cat,method="Exact" if method=="exact" else "ANN",
                      precision=mean(r["precision_10"] for r in q),recall=mean(r["recall_10_all"] for r in q)))
    tables["search_validation"].append(dict(category=cat,efSearch=160,**{f"seed_{s}":v for s,v in zip(SEEDS,vraw)},
                                             three_seed_mean_raw_overlap=mean(vraw)))
    tables["search_settings"].append(dict(category=cat,efSearch=160,seeds="42,43,44",hnsw_users_across_seeds=n*len(SEEDS),
        test_raw_overlap=mean(traw),test_filtered_overlap=recovered.mean(),
        hnsw_recall10_macro_all=mean(timed_recall),hnsw_hits_across_seeds=sum(timed_hits)))
    tables["ef_unseen_by_seed"].extend(sweep)
    for ef in GRID:
        group = [r for r in sweep if int(r["efSearch"])==ef]
        totals = {k:sum(int(r[k]) for r in group) for k in
                   ("exact_slots","overlap_slots","hnsw_hits","exact_hits","only_hnsw","only_exact")}
        tables["ef_unseen_summary"].append(dict(category=cat,efSearch=ef,overlap=totals["overlap_slots"]/totals["exact_slots"],
                           hnsw_macro_recall=mean(float(r["hnsw_macro_recall"]) for r in group),**totals))
    timing = {name:np.percentile(np.concatenate(arrays), [50,95])/1e6 for name,arrays in samples.items()}
    return dict(category=cat,efSearch=160,bpr_training_seeds="42,43,44",test_users=n,rare_catalog_share=rare_share,
        rare_share_of_exact_top10=small/d.size,filtered_top10_overlap=recovered.mean(),recovery_degree_1_to_5=rh/small,
        recovery_degree_6_plus=lh/large,exact_macro_recall_at10=mean(r["recall_10_all"] for r in qualities["exact"]),
        exact_p50_ms=timing["exact"][0],exact_p95_ms=timing["exact"][1],hnsw_macro_recall_at10=mean(timed_recall),
        hnsw_p50_ms=timing["160"][0],hnsw_p95_ms=timing["160"][1],popularity_macro_recall_at10=qualities["popularity"][0]["recall_10_all"],
        popularity_p50_ms="",popularity_p95_ms="")


LINK_STUDY_KEYS = {
    "link_study/observation/baseline": ("category", "seed", "reviewers"),
    "link_study/observation/link_bins": ("category", "reviewers", "incoming_links"),
    "link_study/observation/strata": ("category", "seed", "exact_rank", "reviewers", "incoming_links"),
    "link_study/observation/standardized": ("category", "method", "min_slots_each_group"),
    "link_study/intervention/graphs": ("category", "seed"),
    "link_study/intervention/group_summary": ("scope", "group"),
    "link_study/intervention/group_contrast": ("scope",),
    "link_study/intervention/transitions": ("scope", "group"),
}

ADDITIONAL_TABLES = {
    "selection_census": ("historical/selection_census.csv", ("category",)),
    "pilot_exact": ("historical/pilot_exact.csv", ("category",)),
    "baseline_reconciliation": ("historical/baseline_reconciliation.csv", ("category", "seed")),
    "popularity": ("popularity.csv", ("category",)),
    "popularity_histogram": ("popularity_histogram.csv", ("category", "user_recall")),
    "popularity_contrast": ("popularity_contrast.csv", ("scope", "metric")),
    "history_arms": ("history/history_arms.csv", ("category",)),
    "history_effects": ("history/history_effects.csv", ("category", "split", "metric", "contrast")),
}

ROW_KEYS = {
    "all_history_results/splits": ("category","split"), "all_history_results/by_seed": ("category","method","seed"),
    "all_history_results/summary": ("category","method"), "all_history_results/search_overlap": ("category","seed","efSearch"),
    "ef160_comparison": ("category",), "ef160_recovery_by_degree": ("category","protocol"),
    "search_validation": ("category","efSearch"), "search_settings": ("category","efSearch"),
    "reviewer_degree_thresholds": ("category","seed","cutoff"), "category_availability": ("category",),
    "category_quality": ("category","method"), "ef_unseen_summary": ("category","efSearch"),
    "ef_unseen_by_seed": ("category","seed","efSearch"), "diagnostics": ("category","seed"),
    "bpr_vs_popularity": ("category",), "timing_robustness": ("category","model_seed","test_pass"),
    "hnsw_indegree": ("category","seed","reviewers"), "reviewer_degree_detail": ("category","seed","reviewers"),
    "balanced_latency": ("category","seed","timed_pass","arm"),
    "hnsw_only_cases": ("category","seed"),
    **LINK_STUDY_KEYS,
    **{name: key for name, (_, key) in ADDITIONAL_TABLES.items()},
}


def category_rows(rows, categories):
    selected = set(categories)
    if selected == set(CATEGORIES):
        return rows
    return [row for row in rows if row.get("category", row.get("scope")) in selected]


def graph_table(tables, path, categories):
    """Independent consistency checks combine graph audit rows and recovered slot counts."""
    selected = [r for r in read_csv(path) if r["category"] in categories]
    lookup = {(r["category"],str(r["seed"])):r for r in tables["reviewer_degree_thresholds"] if int(r["cutoff"])==5}
    expected = {(c, str(s), g) for c in categories for s in SEEDS for g in ("1-5","6+")}
    check({(r["category"],r["seed"],r["reviewers"]) for r in selected} == expected and len(selected)==len(expected),
          "Graph audit rows are missing or duplicated.")
    columns = ("category","seed","reviewers","group_catalog_n","group_catalog_mean_in","all_slots","all_incoming_sum",
               "recovered_slots","recovered_incoming_sum","missed_slots","missed_incoming_sum")
    for r in selected:
        measured = lookup[r["category"],r["seed"]]
        band = "lower" if r["reviewers"]=="1-5" else "higher"
        for prefix in ("all_", "recovered_", "missed_"):
            check(int(r[prefix+"slots"]) >= 0 and int(r[prefix+"incoming_sum"]) >= 0, "Negative count in the incoming-edge aggregates")
        check(int(r["all_slots"]) == int(measured[band+"_slots"]) and int(r["recovered_slots"]) == int(measured[band+"_recovered"])
              and int(r["all_slots"]) == int(r["recovered_slots"]) + int(r["missed_slots"])
              and int(r["all_incoming_sum"]) == int(r["recovered_incoming_sum"]) + int(r["missed_incoming_sum"]),
              "Graph aggregates and recommendation slot counts differ")
        tables["hnsw_indegree"].append({k:r[k] for k in columns})


def balanced_table(path, categories):
    rows = [row for row in read_csv(path) if row["category"] in categories]
    arms = ("Exact","Popularity",*[str(ef) for ef in GRID])
    panels = {(str(seed),str(rep)):288 for seed in SEEDS for rep in (1,2,3)}
    panels.update({(str(seed),"all"):864 for seed in SEEDS})
    panels["all","all"] = 2592
    keys = {(r["category"],r["arm"],r["seed"],r["timed_pass"]) for r in rows}
    expected = {(cat,arm,sd,rep) for cat in categories for arm in arms for sd,rep in panels}
    check(keys == expected and len(keys) == len(rows), "Method, seed, or trial combinations do not match the balanced timing design")
    for r in rows:
        check(int(r["users_in_panel"])==288 and int(r["query_timings"])==panels[r["seed"],r["timed_pass"]]
              and 0 < float(r["p50_ms"]) <= float(r["p95_ms"]), "Invalid denominator or quantile for the balanced timing panel")
    return rows


CASE_FIELDS = ("category","seed","exact_filtered_rank","legacy_ef160_hnsw_slot","target_bpr_score","exact_tenth_score",
               "tied_at_exact_cutoff","legacy_ef160_missing_exact_ranks","ef480_hnsw_slot","ef480_missing_exact_ranks")


def check_complete(tables):
    missing = sorted(set(ROW_KEYS) - set(tables))
    check(not missing, "Required aggregates for the PDF are missing: " + ", ".join(missing))
    categories = set(CATEGORIES)
    census = {r["category"] for r in tables["selection_census"]}
    check(len(census) == len(tables["selection_census"]) == 33 and categories <= census, "Category selection census does not match the 33 expected categories")
    for name in ("pilot_exact", "popularity", "history_arms"):
        rows = tables[name]
        check(len(rows) == len(categories) and {r["category"] for r in rows} == categories,
              f"Aggregate rows are required for all four categories: {name}")
    quality = {r["category"]:r for r in tables["ef160_comparison"]}
    for row in tables["popularity"]:
        measured = quality[row["category"]]
        check(same(row["test_macro_recall"], measured["popularity_macro_recall_at10"])
              and same(row["rare_catalog_share"], measured["rare_catalog_share"]),
              f"Popularity split or test recall mismatch: {row['category']}")
    totals = Counter()
    for row in tables["popularity_histogram"]:
        totals[row["category"]] += int(row["users"])
    check(totals == {cat:8000 for cat in CATEGORIES[-2:]}, "Per-user recall histogram mismatch for Patio or Arts")
    contrasts = tables["popularity_contrast"]
    check(len(contrasts) == 1 and contrasts[0]["scope"] == "Arts_minus_Patio", "The popularity contrast uses unexpected categories")
    baseline = {(r["category"], r["seed"], r["reviewers"]): r for r in tables["hnsw_indegree"]}
    observed = tables["link_study/observation/baseline"]
    check(len(observed) == len(baseline) and {(r["category"], r["seed"], r["reviewers"]) for r in observed} == set(baseline),
          "Category, seed, or item group does not match between graph degrees and the observational follow-up")
    for row in observed:
        original = baseline[row["category"], row["seed"], row["reviewers"]]
        check(all(same(v, row[k]) for k, v in original.items()), "Graph degree aggregates differ from the observational baseline")


def compare(reference, tables, categories):
    records = []
    differences = False
    for table, actual in tables.items():
        path = reference / (table+".csv")
        key = ROW_KEYS[table]
        expected = category_rows(read_csv(path), categories)
        def indexed(data):
            by_key = {}
            occurrences = Counter()
            for row in data:
                identifier = tuple(str(row[k]) for k in key)
                if table == "hnsw_only_cases":
                    # Case audits preserve cohort/target order within a category and seed.
                    occurrences[identifier] += 1
                    identifier = (*identifier, occurrences[identifier])
                check(identifier not in by_key, f"Duplicate key: {table} {identifier}")
                by_key[identifier] = row
            return by_key
        left, right = indexed(actual), indexed(expected)
        if left.keys() != right.keys():
            records.append(dict(table=table,column="(row keys)",rows=len(left.keys() | right.keys()),
                                matching_rows=len(left.keys() & right.keys()),max_absolute_difference="",status="difference"))
            differences = True
        common = left.keys() & right.keys()
        if not common:
            if not left and not right:
                records.append(dict(table=table,column="(row keys)",rows=0,matching_rows=0,
                                    max_absolute_difference="",status="match"))
            continue
        check(set(expected[0]) == set(actual[0]), f"Column mismatch with the reference table: {table}")
        for column in expected[0]:
            if column in key:
                continue
            fields = [(left[k][column], right[k][column]) for k in sorted(common)]
            matched = sum(same(a,b) for a,b in fields)
            deltas = []
            for a,b in fields:
                try:
                    deltas.append(abs(float(a)-float(b)))
                except (TypeError,ValueError):
                    pass
            timing = (table=="timing_robustness" and "speedup" in column or column.endswith(("_ms","_seconds"))
                      or table=="link_study/intervention/graphs" and column=="seconds")
            if timing:
                status = "timing_not_measured" if any(a=="" for a,_ in fields) else "timing_remeasured"
            elif column == "archived_list_verified":
                status = "saved_endpoint_metadata"
            else:
                status = "match" if matched==len(fields) else "difference"
                differences |= status=="difference"
            records.append(dict(table=table,column=column,rows=len(fields),matching_rows=matched,
                                max_absolute_difference=max(deltas, default=""),status=status))
    return records, differences


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("work","results","out"):
        parser.add_argument("--"+flag, required=True, type=Path)
    parser.add_argument("--category", choices=CATEGORIES, help="Aggregate only the three seeds in this category")
    parser.add_argument("--with-ranks", action="store_true", help="Include held-out ranks and percentile differences from ranking/.../ranks.npz")
    parser.add_argument("--complete", action="store_true",
                        help="Build the full PDF aggregates for all four categories and follow-ups, including held-out ranks")
    parser.add_argument("--sweep-dir", type=Path, help="Directory containing <category>_<seed>.csv from a separate run")
    parser.add_argument("--skip-raw-grid", action="store_true", help="Skip only the raw width table for legacy runs missing raw_overlap.csv")
    parser.add_argument("--reference", type=Path, help="Reference data directory for comparison")
    parser.add_argument("--require-match", action="store_true", help="Exit with status 1 if values other than timings and archival metadata differ")
    args = parser.parse_args()
    if args.complete and (args.category or args.skip_raw_grid):
        parser.error("--complete requires results both with and without past items for all four categories.")
    args.with_ranks = args.with_ranks or args.complete
    if args.require_match and not args.reference:
        parser.error("--require-match requires --reference.")
    # A fresh output directory prevents mixing subsets, previous runs, and archival data.
    if args.out.exists() and (not args.out.is_dir() or any(args.out.iterdir())):
        parser.error("--out must be a new or empty directory.")
    args.out.mkdir(parents=True, exist_ok=True)
    tables = defaultdict(list)
    categories = (args.category,) if args.category else CATEGORIES
    for name, (relative, _) in ADDITIONAL_TABLES.items():
        path = args.results / relative
        if args.complete:
            check(path.is_file(), f"Missing experiment output required for full reproduction: {path}")
        if args.complete or path.is_file():
            selected = category_rows(read_csv(path), categories)
            if selected:
                tables[name] = selected
    args.baseline = None
    if "baseline_reconciliation" in tables:
        rows = tables["baseline_reconciliation"]
        args.baseline = {(r["category"], int(r["seed"])):r for r in rows}
        check(len(args.baseline) == len(rows) and set(args.baseline) == {(c,s) for c in categories for s in SEEDS},
              "Invalid category and seed combinations in the reconstructed Exact comparison table")
    timing_path = args.results / "popularity_time.csv"
    popularity = {r["category"]:r for r in read_csv(timing_path)} if timing_path.is_file() else {}
    if args.complete:
        check(set(popularity) == set(CATEGORIES), f"Expected popularity timing measurements for each category: {timing_path}")
    case_file = args.results / "analysis" / "hnsw_only_cases.csv"
    args.case_rows = read_csv(case_file) if case_file.is_file() else None
    for category in categories:
        row = aggregate_category(args, category, tables)
        if popularity:
            measured = popularity[category]
            check(measured["method"] == "popularity" and measured["all_rankings_match_reference"] == "True"
                  and int(measured["test_users"]) == row["test_users"] and int(measured["timed_passes"]) == 3
                  and 0 < float(measured["p50_ms"]) <= float(measured["p95_ms"]), "Popularity timing aggregate mismatch")
            for q in ("p50","p95"):
                row["popularity_"+q+"_ms"] = measured[q+"_ms"]
        tables["ef160_comparison"].append(row)
        print(f"{category}: Validation and test aggregation complete", flush=True)
    graph = args.results / "analysis" / "hnsw_indegree.csv"
    if graph.is_file():
        graph_table(tables, graph, categories)
    if args.case_rows is not None:
        tables.setdefault("hnsw_only_cases", [])
    balanced = args.results / "balanced_latency" / "balanced_latency.csv"
    if balanced.is_file():
        tables["balanced_latency"] = balanced_table(balanced, categories)
    for name in LINK_STUDY_KEYS:
        source = args.results / (name + ".csv")
        if source.parent.is_dir():
            tables[name] = category_rows(read_csv(source), categories)
    if args.complete:
        check_complete(tables)
    for name, rows in tables.items():
        write_csv(args.out / (name+".csv"), rows, fields=CASE_FIELDS if name=="hnsw_only_cases" else None)
    if args.reference:
        report, differences = compare(args.reference, tables, categories)
        write_csv(args.out / "comparison.csv", report)
        print(f"Comparison results: {args.out / 'comparison.csv'}")
        if differences and args.require_match:
            raise SystemExit(1)


if __name__ == "__main__":
    main()
