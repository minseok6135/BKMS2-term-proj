"""Add text-matched rare products at the fixed per-user quotas of dual_group_reviewers.

Run from the repository root. In order, run catalog and candidates for each of
the four categories, validation for each category, select, test for each category,
then summarize. The candidates stage used scikit-learn 1.6.1, SciPy 1.15.3
and sparse-dot-topn 1.2.0. Put meta_<category>.jsonl.gz in raw/.
Input metadata: https://mcauleylab.ucsd.edu/public_datasets/data/amazon_2023/raw/meta_categories/
"""
import argparse
import gzip
import html
import json
import re
from pathlib import Path

import numpy as np

from dual_group_reviewers import choices, read_candidates
from improve_hits import counts, read_csv
from search import CATEGORIES, SEEDS, K, NVALID, NTEST, check, csv_write, get_inputs, save_arrays, top_for_user


WORK = Path("work/rq1-all-history")
RAW = Path("raw")
OUT = Path("runs/rare_product_text")
DUAL = Path("runs/dual_group_reviewers")
PEERS = Path("runs/similar_reviewers")
DEPTH = 50
# Relative weight of text when combining the two ranked candidate lists.
WEIGHTS = (0.25, 0.5, 1., 2., 4.)


def catalog(cat):
    """Recover the original split's sorted train-only ASINs and verify every degree."""
    import duckdb
    folder = WORK/cat
    split = json.loads((folder/"split.json").read_text())
    check(split["history_policy"] == "all", "Unexpected split")
    with duckdb.connect(config={"threads": 5, "memory_limit": "10GB"}) as db:
        result = db.execute("""
            WITH pairs AS (
                SELECT user_id, parent_asin, min(timestamp::BIGINT) AS first_review
                FROM read_csv(?, header=true, all_varchar=true) GROUP BY user_id, parent_asin
            ), ranked AS (
                SELECT parent_asin, count(*) OVER (PARTITION BY user_id) AS n,
                       row_number() OVER (PARTITION BY user_id ORDER BY first_review,parent_asin) AS seq
                FROM pairs
            )
            SELECT parent_asin,count(*) AS reviews FROM ranked
            WHERE n>=3 AND seq<=least((4*n)//5,n-2)
            GROUP BY parent_asin ORDER BY parent_asin
        """, [str(RAW/f"{cat}.csv.gz")]).fetchnumpy()
    _, degree = counts(folder,split)
    np.testing.assert_array_equal(result["reviews"], degree)
    save_arrays(OUT/f"catalog_{cat}.npy", asins=np.asarray(result["parent_asin"],dtype=str))
    print(cat, len(degree), "training product IDs verified", flush=True)


def product_text_profiles(cat):
    """Build training-catalog TF-IDF vectors and normalized past-review profiles."""
    from scipy.sparse import csr_matrix
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.preprocessing import normalize

    folder = WORK/cat
    _, degree = counts(folder,json.loads((folder/"split.json").read_text()))
    asins = np.load(OUT/f"catalog_{cat}.npy")
    index = {asin:i for i,asin in enumerate(asins.tolist())}
    documents = [""]*len(index)
    matched = np.zeros(len(index),bool)
    tags = re.compile(r"<[^>]+>")
    with gzip.open(RAW/f"meta_{cat}.jsonl.gz", "rt", encoding="utf-8") as stream:
        for line in stream:
            record = json.loads(line)
            i = index.get(record["parent_asin"])
            if i is None:
                continue
            check(not matched[i], "Duplicate product metadata")
            matched[i] = True
            title = (record["title"] or "").strip()
            description = " ".join(record["description"] or [])
            description = tags.sub(" ",html.unescape(description))
            documents[i] = html.unescape(f"{title} {title} " + " ".join(description.split()[:40])).strip()
    # Vocabulary and document frequencies come only from the training catalog.
    tfidf = TfidfVectorizer(dtype=np.float32, min_df=2, max_df=0.25,
                            stop_words="english", sublinear_tf=True)
    products = tfidf.fit_transform(documents).tocsr()
    rare = np.flatnonzero(degree<=5).astype(np.int32)
    has_text = np.diff(products.indptr)>0
    with np.load(folder/"cohort.npz") as c:
        users, history, hptr = c["users"], c["seen_items"], c["seen_offsets"]
    history_matrix = csr_matrix((np.ones(len(history),np.float32),history,hptr),
                                shape=(len(users),len(degree)))
    profile = normalize(history_matrix @ products)
    return products, profile, users, history, hptr, rare, matched, has_text


def candidates(cat):
    """Find 50 unseen rare products closest to each user's past product texts."""
    from sparse_dot_topn import sp_matmul_topn

    products, profile, users, history, hptr, rare, matched, has_text = product_text_profiles(cat)
    rare_index = products[rare].T.tocsr()
    chunks = []
    for start in range(0,len(users),128):
        end = min(start+128,len(users))
        # Reserve enough room for every already-reviewed item before filtering.
        depth = DEPTH + int(np.diff(hptr[start:end+1]).max())
        matches = sp_matmul_topn(profile[start:end],rare_index,top_n=depth,
                                 threshold=0.,sort=True,n_threads=4)
        for j,i in enumerate(range(start,end)):
            s = slice(matches.indptr[j],matches.indptr[j+1])
            ids,score = rare[matches.indices[s]],matches.data[s]
            unseen = ~np.isin(ids,history[hptr[i]:hptr[i+1]])
            ids,score = ids[unseen],score[unseen]
            order = np.lexsort((ids,-score))[:DEPTH]
            chunks.append(ids[order])
    output = np.concatenate(chunks)
    check(np.all(np.isin(output, rare)), "Common product in text candidates")
    save_arrays(OUT/f"text_{cat}.npz", users=users,ids=output,
                ptr=np.r_[0,np.cumsum([len(v) for v in chunks])])
    csv_write(OUT/f"metadata_{cat}.csv", [dict(category=cat, catalog=len(matched),
              matched=int(matched.sum()), usable=int(has_text.sum()), rare=len(rare),
              usable_rare=int(has_text[rare].sum()), users=len(users),
              users_with_profile=int(np.count_nonzero(np.diff(profile.indptr))))])
    print(cat,"text candidates ready",flush=True)


def evaluate(cat,stage):
    import faiss
    faiss.omp_set_num_threads(1)
    folder = WORK/cat
    with np.load(OUT/f"text_{cat}.npz") as c:
        users,tp,ti = c["users"],c["ptr"],c["ids"]
    with np.load(folder/"cohort.npz") as c:
        np.testing.assert_array_equal(users,c["users"])
    rp,ri,rv = read_candidates(PEERS/f"candidates_{cat}.npz",users)
    check(read_csv(DUAL/"selected.csv")[0]["rule"]=="previous","Unexpected rare baseline rule")
    weight = float(read_csv(PEERS/"selected.csv")[0]["weight"])
    is_test = stage=="test"
    weights = [float(read_csv(OUT/"selected.csv")[0]["text_weight"])] if is_test else WEIGHTS
    part = range(NVALID,NVALID+NTEST) if is_test else range(NVALID)
    rows = []
    for seed in SEEDS:
        split,_,vectors,queries,seen,truth,_ = get_inputs(WORK,cat,seed)
        _,degree = counts(folder,split)
        graph = faiss.read_index(str(folder/str(seed)/"hnsw.faiss"))
        graph.hnsw.efSearch = 160
        if is_test:
            with np.load(DUAL/f"test_{cat}_{seed}.npz") as f:
                np.testing.assert_array_equal(f["users"],users[part])
                quota,ref = f["quota"],f["dual"]
        else:
            with np.load(DUAL/f"allocation_validation_{cat}_{seed}.npz") as f:
                quota = f["quota"]
                saved_hits = f["hit"]
                pos = np.arange(K)
                ref = np.column_stack(((saved_hits[:,0] & (pos<quota[:,None])).sum(1),
                                       (saved_hits[:,1] & (pos<K-quota[:,None])).sum(1)))
        old_hits = np.zeros(len(part),np.int32)
        new_hits = np.zeros((len(part),len(weights)),np.int32)
        targets = old_covered = new_covered = 0
        for j,i in enumerate(part):
            t = truth[i][truth[i]>=0]
            t = t[degree[t]<=5]
            past = seen[i]
            base = top_for_user(graph,queries[i:i+1],past)
            s = slice(rp[i],rp[i+1])
            old_pool = np.union1d(base,ri[s])
            if len(ri[s]):
                bonus = np.zeros(len(old_pool))
                bonus[np.searchsorted(old_pool,ri[s])] = rv[s]
                old = choices(old_pool,vectors[old_pool] @ queries[i]+weight*bonus,len(old_pool))
            else:
                old = base
            old = old[degree[old]<=5]
            text = ti[tp[i]:tp[i+1]]
            pool = np.union1d(old,text)
            targets += len(t)
            old_covered += np.isin(t,old).sum()
            new_covered += np.isin(t,pool).sum()
            n = quota[j]
            old_hits[j] = np.isin(t,old[:n]).sum()
            if not n:
                continue
            check(len(old)>=n and not np.isin(text,past).any(), "Invalid candidate set")
            # Weighted reciprocal rank: both lists reward a high rank, with a
            # bonus for appearing in both. Ties preserve the previous ranking.
            prev = np.zeros(len(pool))
            prev[np.searchsorted(pool,old)] = 1/np.arange(1,len(old)+1)
            content = np.zeros(len(pool))
            content[np.searchsorted(pool,text)] = 1/np.arange(1,len(text)+1)
            for k,w in enumerate(weights):
                ranks = np.lexsort((pool,-prev,-(prev+w*content)))
                new_hits[j,k] = np.isin(t,pool[ranks[:n]]).sum()
        np.testing.assert_array_equal(old_hits,ref[:,0])
        check(new_covered>=old_covered,"Adding candidates lost a target")
        if is_test:
            save_arrays(OUT/f"paired_{cat}_{seed}.npz",users=users[part],old_hits=old_hits,
                        new_hits=new_hits[:,0],quota=quota)
        for k,w in enumerate(weights):
            rows.append(dict(category=cat,seed=seed,text_weight=w,users=len(part),
                    rare_slots=int(quota.sum()),rare_targets=targets,old_covered=int(old_covered),
                    new_covered=int(new_covered),old_hits=int(old_hits.sum()),
                    new_hits=int(new_hits[:,k].sum()),common_hits=int(ref[:,1].sum())))
    csv_write(OUT/f"{stage}_{cat}.csv",rows)
    print(cat,stage,"checked",flush=True)


def select():
    rows = [r for cat in CATEGORIES for r in read_csv(OUT/f"validation_{cat}.csv")]
    hits = {w:sum(int(r["new_hits"]) for r in rows if float(r["text_weight"])==w) for w in WEIGHTS}
    chosen = max(WEIGHTS,key=hits.get)
    csv_write(OUT/"selected.csv",[dict(text_weight=chosen,validation_hits=hits[chosen])])
    print("Validation hits by weight",hits,"selected",chosen,flush=True)


def summarize():
    rows = [r for cat in CATEGORIES for r in read_csv(OUT/f"test_{cat}.csv")]
    check(len(rows)==len(SEEDS)*len(CATEGORIES),"Missing test results")
    counts_by_group = read_csv(Path("data/dual_group_candidate_coverage.csv"))
    previous = {(r["category"],r["seed"]):r for r in counts_by_group if r["group"]=="rare"}
    metrics = ("users","rare_slots","rare_targets","old_covered","new_covered","old_hits","new_hits","common_hits")
    for r in rows:
        old = previous[(r["category"],r["seed"])]
        check(all(int(r[key])==int(old[field]) for key,field in
                  (("old_covered","in_any_candidates"),("rare_targets","future_reviews"),("old_hits","in_final_top10"))),
              "Earlier candidate coverage differs")
    # Resample users within category. Keep all three model seeds for a user together.
    rng = np.random.default_rng(20261207)
    changes = {}
    for cat in CATEGORIES:
        per_seed = []
        for seed in SEEDS:
            with np.load(OUT/f"paired_{cat}_{seed}.npz") as f:
                per_seed.append(f["new_hits"]-f["old_hits"])
        delta, freq = np.unique(np.mean(per_seed,axis=0),return_counts=True)
        changes[cat] = rng.multinomial(int(freq.sum()),freq/freq.sum(),size=10000) @ delta
    changes["All"] = np.sum(list(changes.values()),axis=0)
    summary = []
    for cat in (*CATEGORIES,"All"):
        block = [r for r in rows if cat=="All" or r["category"]==cat]
        counts = {k:sum(int(r[k]) for r in block)/len(SEEDS) for k in metrics}
        low,high = np.quantile(changes[cat],[0.025,0.975])
        summary.append(dict(category=cat,**counts,
                  rare_hit_gain_ci95_low=low,rare_hit_gain_ci95_high=high,
                  old_precision10=(counts["old_hits"]+counts["common_hits"])/(K*counts["users"]),
                  new_precision10=(counts["new_hits"]+counts["common_hits"])/(K*counts["users"])))
    csv_write(Path("data/rare_product_text.csv"),summary)
    print(summary[-1],flush=True)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=("catalog","candidates","validation","select","test","summarize"))
    parser.add_argument("category",nargs="?",choices=CATEGORIES)
    args = parser.parse_args()
    OUT.mkdir(exist_ok=True,parents=True)
    if args.stage in ("catalog","candidates","validation","test") and args.category is None:
        parser.error("category is required for this stage")
    if args.stage=="catalog":
        catalog(args.category)
    elif args.stage=="candidates":
        candidates(args.category)
    elif args.stage in ("validation","test"):
        evaluate(args.category,args.stage)
    elif args.stage=="select":
        select()
    else:
        summarize()
