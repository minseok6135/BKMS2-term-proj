"""Original BPR exact top ten, excluding seen products."""
import json
import numpy as np
from search import K, sha256, dump
from split import save_lists


MODEL_FILES = ('items.f32', 'users.f32')
FIT_OUTPUTS = (*MODEL_FILES, 'training.csv')


def read_record(path):
    if not path.exists():
        return None
    record = json.loads(path.read_text())
    if not isinstance(record, dict):
        raise ValueError(f'Expected a JSON object in {path}')
    return record


def verified_model_hashes(model, category, seed, split_hash, fit, evaluation):
    if fit is not None:
        if fit.get('seed') != seed or fit.get('split_sha256') != split_hash:
            raise ValueError(f'Fit record does not match the seed or split: {model}')
        if 'output_sha256' not in fit and evaluation is None:
            raise ValueError(f'Legacy fit has no output hashes or evaluation to verify it: {model}. '
                             'Rerun prepare and train in a new work directory.')
    if evaluation is not None and (evaluation.get('category') != category or evaluation.get('seed') != seed
                                   or evaluation.get('split_sha256') != split_hash):
        raise ValueError(f'Evaluation does not match the category, seed or split: {model}')
    if len((model / 'training.csv').read_text().splitlines()) != 51:
        raise ValueError('Expected the original 50-epoch Adam fit')
    weights = {name: sha256(model / name) for name in MODEL_FILES}
    if fit is not None and 'output_sha256' in fit:
        outputs = {**weights, 'training.csv': sha256(model / 'training.csv')}
        if fit['output_sha256'] != outputs:
            raise ValueError(f'Training output differs from fit.json: {model}')
    if evaluation is not None:
        expected = evaluation.get('model_sha256', {})
        if any(expected.get(name) != digest for name, digest in weights.items()):
            raise ValueError(f'Model weights differ from evaluation.json: {model}')
    return weights


def checked_reference_search(index, queries, count, seen=None):
    result = np.empty((len(queries), K), dtype=np.int32)
    for i in range(len(queries)):
        _, ids = index.search(queries[i : i + 1], count)
        if seen is None:
            top = ids[0, :K]
        else:
            # At most len(seen[i]) excluded IDs can occur before the tenth eligible one.
            prefix = ids[0, : K + len(seen[i])]
            top = prefix[(prefix >= 0) & ~(prefix[:, None] == seen[i]).any(axis=1)][:K]
        if len(top) != K or top[-1] < 0:
            raise ValueError("Fewer than ten eligible recommendations")
        result[i] = top
    return result


def exact_lists(items, queries, seen, count, raw=None):
    import faiss
    flat = faiss.IndexFlatIP(items.shape[1])
    flat.add(items)
    quality = np.empty((len(queries), K), dtype=np.int32)
    # Score the whole catalog for every query, then expand only rows with too few unseen products.
    for start in range(0, len(queries), 2000):
        _, ids = flat.search(queries[start : start + 2000], min(len(items), 2 * K))
        if raw is not None:
            raw[start : start + len(ids)] = ids[:, :K]
        for row, candidates in enumerate(ids, start):
            past = seen[row]
            eligible = candidates[~np.isin(candidates, past)]
            if len(eligible) < K:
                _, expanded = flat.search(
                    queries[row : row + 1], min(len(items), K + len(past))
                )
                eligible = expanded[0][~np.isin(expanded[0], past)]
            quality[row] = eligible[:K]
    sample = np.linspace(0, len(queries) - 1, min(32, len(queries)), dtype=int)
    reference = checked_reference_search(flat, queries[sample], count, [seen[i] for i in sample])
    scores = np.einsum("qkd,qd->qk", items[quality[sample]], queries[sample])
    ref_scores = np.einsum("qkd,qd->qk", items[reference], queries[sample])
    np.testing.assert_allclose(scores, ref_scores, rtol=2e-5, atol=2e-5)
    if raw is not None:
        reference = checked_reference_search(flat, queries[sample], K)
        raw_scores = np.einsum("qkd,qd->qk", items[raw[sample]], queries[sample])
        ref_scores = np.einsum("qkd,qd->qk", items[reference], queries[sample])
        np.testing.assert_allclose(raw_scores, ref_scores, rtol=2e-5, atol=2e-5)
    return quality



def reconstruct(category, seed, work):
    import faiss
    faiss.omp_set_num_threads(1)
    folder = work / category
    split_path = folder / 'split.json'
    split = json.loads(split_path.read_text())
    split_hash = sha256(split_path)
    case = folder / str(seed)
    model = case / 'adam'
    cohort = folder / 'cohort.npz'
    cohort_hash = sha256(cohort)
    if cohort_hash != split['split_sha256']['cohort.npz']:
        raise ValueError('Cohort does not match split.json')
    dest = case / 'rankings.npz'
    audit = case / 'evaluation.json'
    record = read_record(audit)
    weights = verified_model_hashes(model, category, seed, split_hash, read_record(model / 'fit.json'), record)
    if record is not None and record.get('cohort_sha256') != cohort_hash:
        raise ValueError(f'Evaluation cohort differs from split.json: {case}')
    if dest.exists() and record is not None:
        if record['rankings_sha256'] == sha256(dest):
            with np.load(dest, allow_pickle=False) as lists:
                if 'exact' in lists:
                    return
        raise ValueError(f'Pre-existing ranking or model failed its audit in {case}; use a new work directory')
    with np.load(cohort, allow_pickle=False) as data:
        ids = data['users']
        seen = np.split(data['seen_items'], data['seen_offsets'][1:-1])
    items = np.memmap(model / 'items.f32', mode='r', dtype='float32').reshape(split['train_items'], 65)
    users = np.memmap(model / 'users.f32', mode='r', dtype='float32').reshape(split['train_users'], 64)
    queries = np.column_stack((users[ids], np.ones(len(ids), dtype='float32')))
    exact = exact_lists(items, queries, seen, K + split['max_train_history'])
    save_lists(dest, exact=exact)
    dump(audit, dict(category=category, seed=seed, mode='reconstructed_exact_only',
         cohort_sha256=cohort_hash, split_sha256=split_hash, rankings_sha256=sha256(dest),
         model_sha256=weights, numpy=np.__version__, faiss=faiss.__version__))
