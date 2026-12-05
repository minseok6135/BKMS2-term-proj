"""Trace every future hit unique to HNSW at 160 and recompute the same user's result at 480."""
import csv
import gzip
import json

import numpy as np

from search import CATEGORIES, SEEDS, get_inputs, sha256, top_for_user

FIELDS = ('category','seed','exact_filtered_rank','legacy_ef160_hnsw_slot','target_bpr_score',
          'exact_tenth_score','tied_at_exact_cutoff','legacy_ef160_missing_exact_ranks',
          'ef480_hnsw_slot','ef480_missing_exact_ranks')


def rank_in_list(top, item):
    places = np.flatnonzero(top == item)
    return int(places[0] + 1) if len(places) else 0


def missing_ranks(exact, found):
    return '/'.join(str(i) for i, item in enumerate(exact, 1) if item not in found)


def audited_hits(path, users, rows, targets, exact_hit, ann_hit):
    selected = {}
    count = 0
    with gzip.open(path, 'rt', newline='') as stream:
        for j, row in enumerate(csv.DictReader(stream)):
            if (j >= len(targets) or int(row['target_row']) != j
                    or int(row['user']) != users[rows[j]] or int(row['item']) != targets[j]
                    or int(row['exact_hit']) != exact_hit[j] or int(row['hnsw_hit']) != ann_hit[j]):
                raise ValueError(f'Target audit does not match the cohort and stored lists at row {j}')
            only = ann_hit[j] and not exact_hit[j]
            if (row['cell'] == 'hnsw_only') != only:
                raise ValueError(f'HNSW-only label disagrees with list membership at row {j}')
            if only:
                selected[j] = row
            count += 1
    if count != len(targets):
        raise ValueError('Incomplete target audit')
    return selected


def dot_difference_bound(vectors, query):
    # Two float32 dot products can use different summation orders / FMA kernels.
    # Each differs from the real inner product by at most gamma_d * sum(|x_i q_i|).
    f32 = np.finfo(np.float32)
    du = len(query) * float(f32.eps) / 2
    magnitude = np.abs(vectors.astype(np.float64)) @ np.abs(query.astype(np.float64))
    return (2 * du / (1 - du)) * magnitude + 2 * len(query) * float(f32.tiny)


def filtered_scores(items, query, seen):
    scores = items @ query
    if not np.isfinite(scores).all():
        raise ValueError('Non-finite model score')
    scores[seen] = -np.inf
    return scores


def item_rank(scores, item):
    return 1 + int(np.count_nonzero(scores > scores[item]) + np.count_nonzero(scores[:item] == scores[item]))


def validate_rank_score(items, query, scores, item, rank, score):
    """Check the same target scored by another float32 kernel; ties favor smaller IDs."""
    if (not np.isfinite(score) or not np.isfinite(scores[item]) or not 1 <= rank <= np.isfinite(scores).sum()
            or abs(float(scores[item]) - score) > dot_difference_bound(items[item], query)):
        raise ValueError('Target score or eligible rank disagrees with the fitted model')
    if rank == item_rank(scores, item):
        return
    # Only a changed rank needs the more expensive per-item check. Count candidates
    # that certainly / possibly outrank the reported target under float32 roundoff.
    least = most = 1
    for first in range(0, len(items), 8192):
        block = items[first:first+8192]
        ids = np.arange(first, first+len(block))
        eligible = (ids != item) & np.isfinite(scores[ids])
        error = dot_difference_bound(block, query)
        lower = scores[ids] - error
        upper = scores[ids] + error
        least += np.count_nonzero(eligible & ((lower > score) | ((lower == score) & (ids < item))))
        most += np.count_nonzero(eligible & ((upper > score) | ((upper == score) & (ids < item))))
    if not least <= rank <= most:
        raise ValueError(f'Reported target rank {rank} is outside the float32 bounds [{least}, {most}]')


def run(work, results):
    import faiss

    faiss.omp_set_num_threads(1)
    out = results/'analysis'
    out.mkdir(parents=True, exist_ok=True)
    cases = []
    for category in CATEGORIES:
        for seed in SEEDS:
            meta, evaluation, items, queries, seen, future, lists = get_inputs(work, category, seed)
            nval = meta['validation']['users']
            case = results/'search'/category/str(seed)
            provenance = json.loads((case/'legacy.json').read_text())
            if (any(provenance[k] != evaluation[k] for k in ('category','seed','model_sha256','cohort_sha256','split_sha256'))
                    or provenance['legacy_npz_sha256'] != sha256(case/'legacy.npz')):
                raise ValueError('Stored HNSW lists do not match the model, cohort or audit')
            with np.load(case/'legacy.npz', allow_pickle=False) as saved:
                legacy = saved['ef_160'][nval:]
            with np.load(work/category/'cohort.npz', allow_pickle=False) as cohort:
                users = cohort['users'][nval:]
            all_targets = np.concatenate(future[nval:])
            rows = np.repeat(np.arange(len(legacy)), [len(x) for x in future[nval:]])
            exact = lists[nval:]
            exact_hit = (exact[rows] == all_targets[:, None]).any(axis=1)
            ann_hit = (legacy[rows] == all_targets[:, None]).any(axis=1)
            audited = audited_hits(results/'ranking'/category/str(seed)/'targets.csv.gz',
                                  users, rows, all_targets, exact_hit, ann_hit)
            if not audited:
                continue
            graph_file = case/'hnsw.faiss'
            if sha256(graph_file) != provenance['graph_sha256']:
                raise ValueError('Changed HNSW index')
            index = faiss.read_index(str(graph_file)); index.hnsw.efSearch = 480
            for j, record in audited.items():
                u, item = rows[j], all_targets[j]
                if item < 0:
                    raise ValueError('Cold product in a recommendation list')
                q = queries[nval+u:nval+u+1]
                scores = filtered_scores(items, q[0], seen[nval+u])
                score = scores[item]
                exact_rank = item_rank(scores, item)
                validate_rank_score(items, q[0], scores, item, int(record['bpr_rank']), float(record['bpr_score']))
                wider = top_for_user(index, q, seen[nval+u])
                boundary = scores[exact[u,-1]]
                cases.append((category, seed, exact_rank, rank_in_list(legacy[u],item), round(float(score),8),
                              round(float(boundary),8), bool(score==boundary), missing_ranks(exact[u],legacy[u]),
                              rank_in_list(wider,item), missing_ranks(exact[u],wider)))
    path = out/'hnsw_only_cases.csv'
    tmp = path.with_suffix('.tmp')
    with tmp.open('w', newline='') as stream:
        writer = csv.writer(stream); writer.writerow(FIELDS); writer.writerows(cases)
    tmp.replace(path)
