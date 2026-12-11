"""Paired first-five versus full-history user fold-in on a frozen background BPR model."""
import argparse
import csv
import gzip
import hashlib
import json
import subprocess
import tempfile
from pathlib import Path
from statistics import mean

import numpy as np

CATEGORIES = ("Health_and_Household", "Toys_and_Games", "Patio_Lawn_and_Garden", "Arts_Crafts_and_Sewing")
EXPECTED = dict(zip(CATEGORIES, ((314, 1265), (306, 1249), (276, 1100), (345, 1358))))
SEEDS = (42, 43, 44)
ARMS = ("first5", "full")
METRICS = ("rank_score", "hits", "precision", "recall", "warm_recall")
TRAINING_FILES = ("items.i32", "users.i32", "offsets.i32")


def check(ok, msg):
    if not ok:
        raise ValueError(msg)


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def atomic_json(path, obj):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def write_rows(path, rows):
    writer_open = gzip.open if path.suffix == ".gz" else open
    tmp = path.with_suffix(".tmp")
    with writer_open(tmp, "wt", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)
    tmp.replace(path)


def chrono_rows(conn):
    # Use the same chronological order and item ID mapping as the original split.
    conn.execute("""CREATE TEMP TABLE ranked AS
        SELECT user_id,parent_asin,row_number() OVER (PARTITION BY user_id ORDER BY ts,parent_asin) AS seq,
               count(*) OVER (PARTITION BY user_id) AS n FROM pairs""")
    conn.execute("""CREATE TEMP TABLE retained AS
        SELECT user_id,row_number() OVER (ORDER BY user_id)-1 AS u FROM
        (SELECT DISTINCT user_id FROM ranked WHERE n>=3) t""")
    conn.execute("""CREATE TEMP TABLE training AS
        SELECT user_id,parent_asin,seq FROM ranked WHERE n>=3 AND seq<=least((4*n)//5,n-2)""")
    conn.execute("""CREATE TEMP TABLE catalog AS
        SELECT parent_asin,row_number() OVER (ORDER BY parent_asin)-1 AS i FROM
        (SELECT DISTINCT parent_asin FROM training) t""")
    return conn.execute("""SELECT wanted.pos,retained.user_id,catalog.i
        FROM wanted JOIN retained ON retained.u=wanted.u
        JOIN training ON training.user_id=retained.user_id
        JOIN catalog ON training.parent_asin=catalog.parent_asin ORDER BY wanted.pos,training.seq""").fetchall()


def mapped(ids, mapping):
    result = np.full(len(ids), -1, dtype=np.int32)
    valid = ids >= 0
    result[valid] = mapping[ids[valid]]
    return result


def background_arrays(all_items, all_users, offsets, evaluation_users, catalog_size):
    # Remove all original validation and test users, including histories shorter than six.
    include = np.ones(len(offsets)-1, dtype=bool)
    include[evaluation_users] = False
    remaining = all_items[include[all_users]]
    old_items, compact_items = np.unique(remaining, return_inverse=True)
    mapping = np.full(catalog_size, -1, dtype=np.int32)
    mapping[old_items] = np.arange(len(old_items), dtype=np.int32)
    history_sizes = np.diff(offsets)[include]
    bg_offsets = np.r_[0, np.cumsum(history_sizes)].astype("int32")
    check(bg_offsets[-1] == len(compact_items) and np.all(history_sizes > 0), "Invalid background split")
    arrays = {"items.i32": compact_items.astype("int32"),
              "users.i32": np.repeat(np.arange(len(history_sizes), dtype=np.int32), history_sizes),
              "offsets.i32": bg_offsets}
    return arrays, mapping


def training_checksums(folder, meta):
    if "training_sha256" in meta:
        return meta["training_sha256"]
    # Older manifests remain byte-identical so their completed fits remain usable.
    sidecar = folder / "training_inputs.json"
    if sidecar.is_file():
        saved = json.loads(sidecar.read_text())
        check(saved["background_sha256"] == digest(folder / "background.json"), "Training manifest belongs to another background")
        return saved["training_sha256"]
    return None


def verify_training_files(folder, expected):
    check(expected is not None and set(expected) == set(TRAINING_FILES),
          "Run history.py prepare on the original split to verify these background training files")
    for name in TRAINING_FILES:
        check(digest(folder / name) == expected[name], f"Changed background training input: {name}")


def prepare(args):
    cat = args.category
    source = args.work / cat
    folder = args.out / cat
    folder.mkdir(parents=True, exist_ok=True)
    split = json.loads((source / "split.json").read_text())
    check(split["category"] == cat and split["history_policy"] == "all", "Expected original all-history split")
    src_hash = digest(source / "split.json")
    stamp = folder / "background.json"
    raw = args.raw / (cat + ".csv.gz")
    check(digest(raw) == split["source_sha256"], "Input raw data checksum differs")
    for name, expected in split["split_sha256"].items():
        check(digest(source / name) == expected, f"Original split checksum changed: {name}")
    if stamp.exists():
        saved = json.loads(stamp.read_text())
        check(saved["category"] == cat and saved["source_split_sha256"] == src_hash
              and saved["raw_sha256"] == split["source_sha256"], "Previously prepared source split differs")
        check(saved["paired_sha256"] == digest(folder / "paired.npz"), "Changed paired targets or histories")
        expected = training_checksums(folder, saved)
        if expected is None:
            # Recover the expected bytes from the verified original split, independently of the saved inputs.
            with np.load(source / "cohort.npz", allow_pickle=False) as data:
                evaluation_users = data["users"]
            original = [np.memmap(source / name, mode="r", dtype="int32") for name in TRAINING_FILES]
            arrays, _ = background_arrays(*original, evaluation_users, split["train_items"])
            expected = {name: hashlib.sha256(arr).hexdigest() for name, arr in arrays.items()}
            verify_training_files(folder, expected)
            atomic_json(folder / "training_inputs.json", dict(background_sha256=digest(stamp), training_sha256=expected))
        else:
            verify_training_files(folder, expected)
        return
    with np.load(source / "cohort.npz") as data:
        users, seen, poff, future, foff = (data[k] for k in
            ("users", "seen_items", "seen_offsets", "targets", "future_offsets"))
    nval = split["validation"]["users"]
    eligible = np.flatnonzero(np.diff(poff) >= 6)
    nval_eligible = int((eligible < nval).sum())
    check((nval_eligible, len(eligible)-nval_eligible) == EXPECTED[cat], "Paired cohort size changed")
    import duckdb
    with duckdb.connect() as con:
        con.execute("SET threads=4")
        con.execute("SET memory_limit='16GB'")
        con.execute("""CREATE TEMP TABLE pairs AS
            SELECT user_id,parent_asin,min(timestamp::BIGINT) AS ts
            FROM read_csv(?,header=true,all_varchar=true) GROUP BY user_id,parent_asin""", [str(raw)])
        con.execute("CREATE TEMP TABLE wanted(pos INTEGER, u INTEGER)")
        con.executemany("INSERT INTO wanted VALUES (?,?)", [(i,int(users[p])) for i,p in enumerate(eligible)])
        rows = chrono_rows(con)
    chron = [[] for _ in eligible]
    people = [""] * len(eligible)
    for pos, person, item in rows:
        chron[pos].append(item)
        people[pos] = person
    people = [hashlib.sha256(s.encode()).hexdigest() for s in people]
    check(len(set(people)) == len(people), "Duplicate raw evaluation user")
    all_items = np.memmap(source / "items.i32", mode="r", dtype="int32")
    all_users = np.memmap(source / "users.i32", mode="r", dtype="int32")
    offsets = np.memmap(source / "offsets.i32", mode="r", dtype="int32")
    for i,p in enumerate(eligible):
        uid = users[p]
        raw_ordered = np.sort(chron[i])
        check(np.array_equal(raw_ordered, seen[poff[p]:poff[p+1]])
              and np.array_equal(raw_ordered, all_items[offsets[uid]:offsets[uid+1]]),
              "Chronological reconstruction disagrees with original history")
    arrays, mapping = background_arrays(all_items, all_users, offsets, users, split["train_items"])
    for name, arr in arrays.items():
        arr.tofile(folder / name)
    old_future = [future[foff[p]:foff[p+1]] for p in eligible]
    flat_future = np.concatenate(old_future)
    np.savez_compressed(folder / "paired.npz", users=users[eligible], people=np.array(people),
        histories=mapped(np.concatenate(chron), mapping), past_offsets=np.r_[0,np.cumsum([len(x) for x in chron])],
        original_targets=flat_future, targets=mapped(flat_future, mapping),
        future_offsets=np.r_[0,np.cumsum([len(x) for x in old_future])], validation_count=nval_eligible)
    atomic_json(stamp, dict(category=cat, source_split_sha256=src_hash, raw_sha256=split["source_sha256"],
        train_users=len(arrays["offsets.i32"])-1, train_items=int(np.sum(mapping >= 0)),
        train_interactions=len(arrays["items.i32"]), training_sha256={name: digest(folder / name) for name in TRAINING_FILES},
        original_catalog=split["train_items"], excluded_evaluation_users=len(users),
        validation_users=nval_eligible, test_users=int(len(eligible)-nval_eligible),
        paired_sha256=digest(folder / "paired.npz")))
    print(cat, "background prepared", flush=True)


def fit_user(history, vectors, seed, user):
    # Indices refer to chronological positions, including unavailable products in the first five.
    keep = np.flatnonzero(history >= 0)
    pos_ids = history[keep]
    short_count = int((keep < 5).sum())
    counts = (short_count, len(keep))
    check(len(np.unique(pos_ids)) == len(pos_ids) and len(vectors)-len(pos_ids) >= 10,
          "Expected unique positives and at least ten unseen candidates")
    rng = np.random.default_rng([seed, int(user)])
    initial = rng.normal(0, .1, 64).astype(np.float64)
    q = np.tile(initial, (2,1))
    m = np.zeros_like(q)
    v = np.zeros_like(q)
    pos = vectors[pos_ids]
    # Map uniform draws on the complement by skipping the gaps occupied by seen IDs.
    gaps = np.sort(pos_ids) - np.arange(len(pos_ids))
    for t in range(1, 51):
        draw = rng.integers(len(vectors)-len(pos_ids), size=len(pos_ids))
        negative = draw + np.searchsorted(gaps, draw, side="right")
        neg = vectors[negative]
        diff = (pos[:, :64] - neg[:, :64]).astype(np.float64)
        bias = pos[:, 64] - neg[:, 64]
        for a,n in enumerate(counts):
            if n == 0:
                continue
            margin = diff[:n] @ q[a] + bias[:n]
            mult = 1 / (1 + np.exp(np.clip(margin,-60,60)))
            g = .1*q[a] - np.mean(mult[:,None]*diff[:n], axis=0)
            m[a] = .9*m[a] + .1*g
            v[a] = .999*v[a] + .001*g*g
            q[a] -= .01*(m[a]/(1-.9**t))/(np.sqrt(v[a]/(1-.999**t)) + 1e-8)
    for a,n in enumerate(counts):
        if n == 0:
            q[a] = 0  # bias-only score
    return q.astype("float32"), counts


def rank_targets(scores, history, targets):
    scores[history[history >= 0]] = -np.inf
    out = np.zeros(len(targets), dtype=np.int32)
    for j,target in enumerate(targets):
        if target >= 0:
            score = scores[target]
            check(np.isfinite(score), "Scoring produced a nonfinite or seen target")
            # Ties go to the lexically smaller original product (remapping preserves the order).
            out[j] = 1 + np.count_nonzero(scores > score) + np.count_nonzero(scores[:target] == score)
    return out


def evaluate(folder, case, vectors, seed, category):
    with np.load(folder / "paired.npz") as data:
        uid = data["users"]
        people = data["people"]
        history = np.split(data["histories"], data["past_offsets"][1:-1])
        target = np.split(data["targets"], data["future_offsets"][1:-1])
        original = np.split(data["original_targets"], data["future_offsets"][1:-1])
        nv = int(data["validation_count"])
    users, targets = [], []
    for start in range(0, len(uid), 16):
        stop = min(len(uid), start+16)
        fold = [fit_user(history[i], vectors, seed, uid[i]) for i in range(start,stop)]
        factors = np.stack([entry[0] for entry in fold]).reshape(-1,64)
        q = np.column_stack((factors,np.ones(len(factors),dtype="float32")))
        scores = (q @ vectors.T).reshape(stop-start,2,-1)
        for b,(i,(_,counts)) in enumerate(zip(range(start,stop),fold)):
            row = dict(category=category, seed=seed, split="validation" if i<nv else "test",
                       person=people[i], user=int(uid[i]), history=len(history[i]),
                       first5_positives=counts[0], full_positives=counts[1], targets=len(target[i]),
                       warm=int((target[i]>=0).sum()), candidates=len(vectors)-counts[1])
            arm_ranks = {}
            for a,arm in enumerate(ARMS):
                ranks = rank_targets(scores[b,a], history[i], target[i])
                warm_ranks = ranks[ranks>0]
                hits = int((warm_ranks<=10).sum())
                metrics = (float(np.mean(100*(row["candidates"]-warm_ranks)/(row["candidates"]-1)))
                           if len(warm_ranks) else "", hits, hits/10, hits/len(ranks),
                           hits/len(warm_ranks) if len(warm_ranks) else "")
                row.update({arm+"_"+m: val for m,val in zip(METRICS,metrics)})
                arm_ranks[arm] = ranks
            users.append(row)
            for j,prod in enumerate(original[i]):
                targets.append(dict(category=category, seed=seed, split=row["split"], user=row["user"],
                                    original_target=int(prod), warm=int(target[i][j]>=0),
                                    first5_rank=int(arm_ranks["first5"][j]), full_rank=int(arm_ranks["full"][j])))
    write_rows(case / "target_ranks.csv.gz", targets)
    write_rows(case / "users.csv.gz", users)


def fit(args):
    folder = args.out / args.category
    meta = json.loads((folder / "background.json").read_text())
    check(meta["category"] == args.category and meta["paired_sha256"] == digest(folder / "paired.npz"),
          "Changed paired targets, histories or category")
    verify_training_files(folder, training_checksums(folder, meta))
    trainer_hash = digest(args.trainer)
    case = folder / str(args.seed)
    case.mkdir(exist_ok=True)
    # Only item parameters enter fold-in. The trainer also emits a large background user matrix.
    # Its temporary directory is released once the pair of rankings is durable.
    if (case / "completed.json").exists():
        saved = json.loads((case / "completed.json").read_text())
        check(saved["category"] == args.category and saved["seed"] == args.seed
              and saved["trainer_sha256"] == trainer_hash, "Completed fit used a different category, seed or trainer")
        check(saved["background_sha256"] == digest(folder / "background.json")
              and saved["users_sha256"] == digest(case / "users.csv.gz")
              and saved["ranks_sha256"] == digest(case / "target_ranks.csv.gz"), "Changed finished outputs")
        return
    with tempfile.TemporaryDirectory(dir=case) as temp:
        model = Path(temp)
        subprocess.run([str(args.trainer.resolve()),str(folder),str(model),str(args.seed),"adam","50"],check=True)
        item_file = model / "items.f32"
        check(len((model / "training.csv").read_text().splitlines())==51, "Incomplete BPR training")
        (model / "training.csv").replace(case / "training.csv")
        # A mapped file kept alive at directory cleanup leaves an open .nfs file on GSDS.
        vectors = np.fromfile(item_file, dtype="float32").reshape(meta["train_items"],65)
        evaluate(folder,case,vectors,args.seed,args.category)
        atomic_json(case / "completed.json",dict(category=args.category,seed=args.seed,
            background_sha256=digest(folder / "background.json"),item_model_sha256=digest(item_file),
            trainer_sha256=trainer_hash, users_sha256=digest(case / "users.csv.gz"),
            ranks_sha256=digest(case / "target_ranks.csv.gz")))
    print(args.category,args.seed,"paired Exact ranking complete",flush=True)


def metric_array(rows):
    return np.array([[[float(row[arm+"_"+metric]) if row[arm+"_"+metric] != "" else np.nan
                       for metric in METRICS] for arm in ARMS] for row in rows])


def describe(category, seed, split, arm, records, values):
    return dict(category=category,seed=seed,split=split,arm=arm,users=len(records),
                targets=sum(int(r["targets"]) for r in records),warm=sum(int(r["warm"]) for r in records),
                users_without_warm=sum(int(r["warm"])==0 for r in records),
                first5_no_positives=sum(int(r["first5_positives"])==0 for r in records),
                full_no_positives=sum(int(r["full_positives"])==0 for r in records),
                no_added_positives=sum(r["first5_positives"]==r["full_positives"] for r in records),
                hit_count=int(values[:,1].sum()),
                **{metric:float(np.nanmean(values[:,i])) for i,metric in enumerate(METRICS)})


def intervals(groups, replicates=2000):
    """Each person has one bootstrap weight across categories, arms and seeds."""
    all_people = np.unique(np.concatenate([p for p,_ in groups]))
    n = len(all_people)
    num = np.zeros((n,len(groups),len(METRICS)),dtype=float)
    den = np.zeros_like(num)
    for col,(people,delta) in enumerate(groups):
        ids = np.searchsorted(all_people, people)
        check(len(np.unique(ids)) == len(ids), "Duplicate person in a category")
        num[ids,col] = np.nan_to_num(delta)
        den[ids,col] = np.isfinite(delta)
    point = np.mean(num.sum(axis=0)/den.sum(axis=0),axis=0)
    rng = np.random.default_rng(20261203)
    runs = []
    for start in range(0,replicates,50):
        weights = rng.multinomial(n,np.full(n,1/n),size=min(50,replicates-start))
        weighted_sum = (weights @ num.reshape(n,-1)).reshape(-1,len(groups),len(METRICS))
        weighted_den = (weights @ den.reshape(n,-1)).reshape(weighted_sum.shape)
        estimates = np.divide(weighted_sum, weighted_den, out=np.full_like(weighted_sum,np.nan),where=weighted_den>0)
        runs.append(np.mean(estimates,axis=1))
    ci = np.nanquantile(np.concatenate(runs),[.025,.975],axis=0)
    return point,ci


def summarize(args):
    details, effects = [], []
    split = "test"
    groups = []
    for cat in CATEGORIES:
        background = args.out / cat / "background.json"
        background_hash = digest(background) if background.is_file() else None
        reference_cohort = None
        trainer_hash = None
        seeds = []
        for seed in SEEDS:
            folder = args.out / cat / str(seed)
            meta = json.loads((folder / "completed.json").read_text())
            file = folder / "users.csv.gz"
            if background_hash is None:
                background_hash = meta["background_sha256"]
            check(meta["category"] == cat and meta["seed"] == seed and meta["background_sha256"] == background_hash
                  and meta["users_sha256"] == digest(file), "Changed category, seed, background or completed user results")
            if trainer_hash is None:
                trainer_hash = meta["trainer_sha256"]
            check(meta["trainer_sha256"] == trainer_hash, "Seeds used different background trainers")
            with gzip.open(file,"rt",newline="") as f:
                rows = [r for r in csv.DictReader(f) if r["split"] == split]
            check(all(r["category"] == cat and int(r["seed"]) == seed for r in rows), "User rows belong to another fit")
            people = np.array([r["person"] for r in rows])
            cohort = [tuple(r[k] for k in ("person", "user", "history", "targets", "warm",
                                           "first5_positives", "full_positives", "candidates")) for r in rows]
            if reference_cohort is None:
                reference_cohort = cohort
            check(cohort == reference_cohort, "Seeds use different people, histories, target counts or order")
            check(len(people)==EXPECTED[cat][int(split=="test")], "Paired report denominator changed")
            values = metric_array(rows)
            for a,arm in enumerate(ARMS):
                details.append(describe(cat,seed,split,arm,rows,values[:,a]))
            seeds.append(values[:,1]-values[:,0])
        groups.append((people,np.mean(seeds,axis=0)))
    for label, selected in list(zip(CATEGORIES,([g] for g in groups))) + [("Equal_category_mean",groups)]:
        point,ci = intervals(selected)
        for i,metric in enumerate(METRICS):
            effects.append(dict(category=label,split=split,metric=metric,contrast="full_minus_first5",
                                estimate=point[i],ci95_low=ci[0,i],ci95_high=ci[1,i],
                                bootstrap_user_clusters=len(set().union(*(set(p) for p,_ in selected))),
                                bootstrap_replicates=2000))
    report_rows = []
    for category in CATEGORIES:
        tests = [r for r in details if r["category"] == category and r["split"] == "test"]
        row = dict(category=category)
        for field in ("users", "warm", "targets", "users_without_warm"):
            values = {r[field] for r in tests}
            check(len(values) == 1, f"{category}: paired denominators differ")
            row[field] = values.pop()
        for arm in ARMS:
            group = [r for r in tests if r["arm"] == arm]
            check(sorted(r["seed"] for r in group) == list(SEEDS), "Missing training seed")
            for field in ("rank_score", "hit_count", "precision", "recall", "warm_recall"):
                row[arm + "_" + field] = mean(r[field] for r in group)
        report_rows.append(row)
    write_rows(args.out / "history_arms.csv", report_rows)
    write_rows(args.out / "history_effects.csv", [r for r in effects if r["split"] == "test"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    task = parser.add_subparsers(dest="action", required=True)
    prepare_cli = task.add_parser("prepare")
    prepare_cli.add_argument("--work",required=True,type=Path)
    prepare_cli.add_argument("--raw",required=True,type=Path,help="Directory of original category CSV.GZ files")
    fit_cli = task.add_parser("fit")
    fit_cli.add_argument("--seed",required=True,type=int,choices=SEEDS)
    fit_cli.add_argument("--trainer",required=True,type=Path)
    summary_cli = task.add_parser("summarize")
    for sub in (prepare_cli,fit_cli):
        sub.add_argument("--category",required=True,choices=CATEGORIES)
    for sub in (prepare_cli,fit_cli,summary_cli):
        sub.add_argument("--out",required=True,type=Path)
    args = parser.parse_args()
    {"prepare":prepare, "fit":fit, "summarize":summarize}[args.action](args)


if __name__ == "__main__":
    main()
