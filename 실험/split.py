"""Chronological main and first-five pilot splits from the original future.py preparation."""
import json
from pathlib import Path
import numpy as np
from search import NVALID as N_VALID, NTEST as N_TEST, sha256, dump

SAMPLE_SEED = 20261118


def save_lists(path, **arrays):
    tmp = path.with_suffix('.tmp')
    with tmp.open('wb') as stream:
        np.savez(stream, **arrays)
    tmp.replace(path)


def prepare(category, raw_dir, work, history_policy="all"):
    if history_policy not in ("all", "five"):
        raise ValueError("Expected all or five for the history policy")
    source = json.loads(Path(__file__).with_name('sources.json').read_text())[category]
    raw = raw_dir / (category + '.csv.gz')
    if sha256(raw) != source['sha256']:
        raise ValueError(f'Source checksum differs for {raw}. See sources.json.')
    existing = work / category / 'split.json'
    if existing.exists():
        split = json.loads(existing.read_text())
        if (split.get('category') != category or split.get('history_policy') != history_policy
                or split.get('source_sha256') != source['sha256'] or split.get('sample_seed') != SAMPLE_SEED):
            raise ValueError(f'Existing split differs at {existing}; use a new work directory')
        for name in ('users.i32', 'items.i32', 'offsets.i32', 'cohort.npz'):
            if sha256(existing.parent / name) != split['split_sha256'][name]:
                raise ValueError(f'Existing split file has changed: {name}')
        return
    _prepare(category, raw, work, source, history_policy)


def _prepare(category, raw, work, source, history_policy="all"):
    import duckdb
    folder = work / category
    folder.mkdir(exist_ok=True, parents=True)
    with duckdb.connect() as db:
        db.execute("SET threads=6")
        db.execute("SET memory_limit='20GB'")
        db.execute(
            """
            CREATE TEMP TABLE pairs AS
            SELECT user_id, parent_asin, min(timestamp::BIGINT) AS ts
            FROM read_csv(?,header=true,all_varchar=true) GROUP BY user_id,parent_asin
        """,
            [str(raw)],
        )
        db.execute("""
            CREATE TEMP TABLE users AS
            SELECT user_id,n,(row_number() OVER(ORDER BY user_id)-1)::INTEGER AS u
            FROM (SELECT user_id, count(*) AS n FROM pairs GROUP BY user_id HAVING count(*)>=3)
        """)
        sizes = db.execute("SELECT n FROM users ORDER BY u").fetchnumpy()["n"]
        pool = np.arange(len(sizes), dtype=np.int32)
        if history_policy == "five":
            pool = pool[sizes >= 7]
        sample = np.random.default_rng(SAMPLE_SEED).choice(
            pool, N_VALID + N_TEST, replace=False
        )
        db.execute(
            "CREATE TEMP TABLE cohort AS SELECT unnest(?::INTEGER[]) AS u, unnest(range(?)) AS pos",
            [sample.tolist(), len(sample)],
        )
        db.execute(
            """
            CREATE TEMP TABLE ranked AS
            SELECT u, parent_asin, pos, row_number() OVER(PARTITION BY u ORDER BY ts,parent_asin) AS seq,
                   CASE WHEN ? = 'all' THEN least((4*n)//5, n-2)
                        WHEN pos IS NULL THEN n-2 ELSE 5 END AS cutoff
            FROM pairs JOIN users USING(user_id) LEFT JOIN cohort USING(u)
        """, [history_policy],
        )
        db.execute("""
            CREATE TEMP TABLE items AS SELECT parent_asin, (row_number() OVER(ORDER BY parent_asin)-1)::INTEGER AS i
            FROM (SELECT DISTINCT parent_asin FROM ranked WHERE seq<=cutoff)
        """)
        tr = db.execute("""
            SELECT u,i FROM ranked JOIN items USING(parent_asin) WHERE seq<=cutoff ORDER BY u,i
        """).fetchnumpy()
        # Negative IDs identify distinct future products outside the train-only search catalog.
        future = db.execute("""
            WITH held AS (
                SELECT pos,seq,parent_asin,i FROM ranked LEFT JOIN items USING(parent_asin)
                WHERE pos IS NOT NULL AND seq>cutoff
            ), cold AS (
                SELECT parent_asin, -(row_number() OVER (ORDER BY parent_asin))::INTEGER AS unknown_id
                FROM (SELECT DISTINCT parent_asin FROM held WHERE i IS NULL)
            )
            SELECT pos, coalesce(i,unknown_id)::INTEGER AS i FROM held LEFT JOIN cold USING(parent_asin)
            ORDER BY pos,seq
        """).fetchnumpy()
        user_count = db.execute("SELECT count(*) FROM users").fetchone()[0]
    users, items = tr["u"], tr["i"]
    history = np.bincount(users)
    offsets = np.r_[0, history.cumsum()].astype("int32")
    degree = np.bincount(items)
    counts = np.bincount(future["pos"])
    future_offsets = np.r_[0, counts.cumsum()].astype("int32")
    targets = future["i"]
    seen = [items[offsets[u] : offsets[u + 1]] for u in sample]
    expected = np.minimum(4 * sizes // 5, sizes - 2)
    if history_policy == "five":
        expected = sizes - 2
        expected[sample] = 5
    np.testing.assert_array_equal(history, expected)
    np.testing.assert_array_equal(counts, sizes[sample] - history[sample])
    if (
        len(history) != user_count
        or user_count != source["retained_users"]
        or len(counts) != len(sample)
        or counts.min() < 2
        or not (degree > 0).all()
        or sizes.sum() - 2 * len(sizes) != source["train_interactions"]
    ):
        raise ValueError("Future split disagrees with the source census")
    for prior, held in zip(seen, np.split(targets, future_offsets[1:-1]), strict=True):
        if np.unique(held).size != len(held) or np.intersect1d(prior, held).size:
            raise ValueError("Repeat or leaked target product")
    for name, data in (("users", users), ("items", items), ("offsets", offsets)):
        dst = folder / f"{name}.i32"
        tmp = dst.with_suffix(".tmp")
        data.tofile(tmp)
        tmp.replace(dst)
    save_lists(
        folder / "cohort.npz",
        users=sample,
        seen_items=np.concatenate(seen),
        seen_offsets=np.r_[0, np.cumsum(history[sample])],
        future_offsets=future_offsets,
        targets=targets,
    )
    audit = {
        "category": category,
        "sample_seed": SAMPLE_SEED,
        "source_sha256": source["sha256"],
        "train_users": len(history),
        "train_items": len(degree),
        "train_interactions": len(items),
        "eligible_users": len(pool),
        "max_train_history": int(history.max()),
        "history_policy": history_policy,
        "train_item_degree_le5_ratio": float(np.mean(degree <= 5)),
        "split_sha256": {
            name: sha256(folder / name)
            for name in ("users.i32", "items.i32", "offsets.i32", "cohort.npz")
        },
    }
    for stage, sl in (
        ("validation", slice(0, N_VALID)),
        ("test", slice(N_VALID, None)),
    ):
        ns = counts[sl]
        cold = (
            targets[: future_offsets[N_VALID]]
            if stage == "validation"
            else targets[future_offsets[N_VALID] :]
        )
        audit[stage] = {
            "users": len(ns),
            "min_history": int(history[sample[sl]].min()),
            "mean_history": float(history[sample[sl]].mean()),
            "median_history": float(np.median(history[sample[sl]])),
            "max_history": int(history[sample[sl]].max()),
            "history_above_five": int((history[sample[sl]] > 5).sum()),
            "targets": int(ns.sum()),
            "cold_targets": int((cold < 0).sum()),
            "mean_targets": float(ns.mean()),
            "min_targets": int(ns.min()),
            "max_targets": int(ns.max()),
            "users_above_ten": int((ns > 10).sum()),
        }
    dump(folder / "split.json", audit)
    print(category, audit["test"], flush=True)
