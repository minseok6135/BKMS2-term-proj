"""Small-data, in-memory reference used only to verify the scalable worker."""
from collections import Counter, defaultdict
from statistics import median


def reference(rows, category="Synthetic"):
    raw_users = {str(r[0]) for r in rows}
    raw_items = {str(r[1]) for r in rows}
    earliest = {}
    for user, item, timestamp, *unused in rows:
        key = str(user), str(item)
        earliest[key] = min(earliest.get(key, int(timestamp)), int(timestamp))
    histories = defaultdict(list)
    for (user, item), timestamp in earliest.items():
        histories[user].append((timestamp, item))
    histories = {user: sorted(history) for user, history in histories.items()}
    retained = {user: history for user, history in histories.items() if len(history) >= 3}
    train = {user: [item for timestamp, item in history[:-2]] for user, history in retained.items()}
    valid = {user: history[-2][1] for user, history in retained.items()}
    test = {user: history[-1][1] for user, history in retained.items()}
    degrees = Counter(item for items in train.values() for item in items)
    catalog = set(degrees)
    hist = Counter(len(items) for items in train.values())
    degree_hist = Counter(degrees.values())
    val_cold = sum(item not in catalog for item in valid.values())
    test_cold = sum(item not in catalog for item in test.values())
    n = len(retained)
    summary = dict(
        category=category,
        raw_users=len(raw_users), raw_items=len(raw_items), raw_interactions=len(rows),
        deduplicated_interactions=len(earliest), duplicate_records_removed=len(rows)-len(earliest),
        users_with_one_item=sum(len(h) == 1 for h in histories.values()),
        users_with_two_items=sum(len(h) == 2 for h in histories.values()),
        excluded_users=len(histories)-n, retained_users=n,
        train_interactions=sum(degrees.values()), validation_interactions=n, test_interactions=n,
        train_items=len(catalog), validation_cold_targets=val_cold,
        validation_cold_target_ratio=val_cold/n if n else None,
        test_cold_targets=test_cold, test_cold_target_ratio=test_cold/n if n else None,
        item_degree_one_ratio=degree_hist[1]/len(catalog) if catalog else None,
        item_degree_le5_ratio=sum(count for degree, count in degree_hist.items() if degree <= 5)/len(catalog) if catalog else None,
        item_degree_mean=sum(degrees.values())/len(catalog) if catalog else None,
        item_degree_median=median(degrees.values()) if catalog else None,
        max_train_history=max(hist, default=0),
    )
    capacities = defaultdict(list)
    for user, items in train.items():
        h = len(items)
        val_warm = int(valid[user] in catalog)
        test_warm = int(test[user] in catalog)
        val_candidates = len(catalog.difference(items))
        test_candidates = len(catalog.difference([*items, valid[user]]))
        assert val_candidates == len(catalog) - h
        assert test_candidates == len(catalog) - h - val_warm
        capacities[h].append(dict(val_warm=val_warm, test_warm=test_warm,
                                 val_candidates=val_candidates, test_candidates=test_candidates))
    return dict(summary=summary, history_histogram=dict(hist), degree_histogram=dict(degree_hist),
                capacities=dict(capacities), train=train, valid=valid, test=test)
