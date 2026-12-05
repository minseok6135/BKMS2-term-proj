"""Run the four original category experiments from raw reviews or existing split/model artifacts."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from contextlib import contextmanager
import fcntl
import json
import multiprocessing
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent
CATEGORIES = ('Health_and_Household', 'Toys_and_Games', 'Patio_Lawn_and_Garden', 'Arts_Crafts_and_Sewing')
SEEDS = (42, 43, 44)
STAGES = ('compile', 'prepare', 'train', 'exact', 'search', 'rank', 'degree', 'graph', 'cutoff', 'timing', 'link-study')


@contextmanager
def lock(directory):
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / '.experiment.lock').open('a') as handle:
        fcntl.flock(handle, fcntl.LOCK_EX)
        yield


def compile_trainer(work, compiler):
    directory = work / 'bin'
    directory.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=directory) as scratch:
        out = Path(scratch) / 'train'
        subprocess.run([compiler, '-O3', '-march=native', '-std=c++17', '-fno-math-errno',
                        str(HERE / 'native/train.cpp'), '-o', str(out)], check=True)
        out.replace(directory / 'train')


def train_model(folder, seed, trainer):
    from exact import FIT_OUTPUTS, read_record, verified_model_hashes
    from search import dump, sha256
    split = json.loads((folder / 'split.json').read_text())
    for name in ('items.i32','users.i32','offsets.i32'):
        if sha256(folder / name) != split['split_sha256'][name]:
            raise ValueError(f'Training input differs from split.json: {name}')
    case = folder / str(seed)
    case.mkdir(exist_ok=True)
    dest = case / 'adam'
    inputs = {'seed': seed, 'trainer_sha256': sha256(trainer), 'split_sha256': sha256(folder / 'split.json')}
    if dest.exists():
        fit = read_record(dest / 'fit.json')
        if fit is None or any(fit.get(key) != value for key, value in inputs.items()):
            raise FileExistsError(f'Existing model at {dest}; run exact/search with it or use a new work directory')
        verified_model_hashes(dest, folder.name, seed, inputs['split_sha256'], fit, read_record(case / 'evaluation.json'))
        return
    with tempfile.TemporaryDirectory(dir=case) as scratch:
        out = Path(scratch) / 'adam'
        subprocess.run([str(trainer), str(folder), str(out), str(seed), 'adam', '50'], check=True)
        outputs = {name: sha256(out / name) for name in FIT_OUTPUTS}
        dump(out/'fit.json', {**inputs, 'output_sha256': outputs})
        out.rename(dest)


def case_stage(stage, args, category, seed):
    folder = args.work / category
    if stage == 'train':
        train_model(folder, seed, args.trainer or args.work/'bin/train')
    elif stage == 'exact':
        from exact import reconstruct
        reconstruct(category, seed, args.work)
    elif stage == 'search':
        import faiss
        import search
        from sweep import run
        faiss.omp_set_num_threads(1)
        opts = SimpleNamespace(category=category, seed=seed, work=args.work, out=args.results/'search')
        search.build(faiss, opts)
        search.benchmark_seed(faiss, opts, seed, (160,))
        run(args.work, opts.out, category, seed)
    elif stage == 'rank':
        subprocess.run([sys.executable,'-B',str(HERE/'ranking.py'),'--split',str(folder),'--seed',str(seed),
                        '--ann',str(args.results/'search'/category/str(seed)/'legacy.npz'),
                        '--output',str(args.results/'ranking'/category/str(seed))],check=True)


def timing_cores():
    """Choose one available logical CPU per physical core on the current Linux node."""
    cores = {}
    for cpu in sorted(os.sched_getaffinity(0)):
        topology = Path(f'/sys/devices/system/cpu/cpu{cpu}/topology')
        siblings = (topology / 'thread_siblings_list').read_text().strip()
        cores.setdefault(siblings, cpu)
    if len(cores) < len(CATEGORIES):
        raise ValueError('Original timing requires four available physical CPU cores on one node')
    return list(cores.values())


def original_search_job(work, out, cpu, category, build_seed):
    # Each job starts a fresh interpreter and pins itself before loading Faiss or BLAS.
    os.sched_setaffinity(0, {cpu})
    os.environ['OMP_PROC_BIND'] = 'TRUE'
    import faiss
    import search
    faiss.omp_set_num_threads(1)
    search.check(faiss.omp_get_max_threads() == 1 and os.sched_getaffinity(0) == {cpu},
                 'Could not pin a single-threaded search worker')
    opts = SimpleNamespace(category=category, seed=build_seed, work=work, out=out)
    if build_seed is not None:
        search.build(faiss, opts)
        return
    # Preserve the second HNSW call actually interleaved with Exact and ef=160.
    auxiliary_ef = 320 if category == 'Health_and_Household' else 480
    for seed in SEEDS:
        search.benchmark_seed(faiss, opts, seed, (160, auxiliary_ef))


def original_search(args):
    out = args.results / 'search'
    cores = args.timing_cpus
    builds = [(c, s) for c in CATEGORIES for s in SEEDS]
    benchmarks = [(c, None) for c in CATEGORIES]
    # The original Slurm arrays built all 12 indices before starting the four timed jobs.
    for phase in (builds, benchmarks):
        for start in range(0, len(phase), len(cores)):
            batch = phase[start:start + len(cores)]
            with ProcessPoolExecutor(max_workers=len(batch), mp_context=multiprocessing.get_context('spawn')) as pool:
                jobs = [pool.submit(original_search_job, args.work, out, cpu, cat, seed)
                        for cpu, (cat, seed) in zip(cores, batch)]
                for job in jobs:
                    job.result()
    from sweep import run
    for category, seed in builds:
        run(args.work, out, category, seed)


def run_link_study(args):
    scripts = HERE / 'link_study'
    aggregates = args.results / 'link_study'
    slots = args.results / 'link_study_slots'
    search_inputs = ['--work', str(args.work), '--search', str(args.results / 'search')]
    observe = [sys.executable, '-B', str(scripts / 'observational.py'), *search_inputs,
               '--out', str(aggregates / 'observation')]
    graph_baseline = args.results / 'analysis' / 'hnsw_indegree.csv'
    if graph_baseline.is_file():
        observe.extend(['--reference', str(graph_baseline)])
    subprocess.run(observe, check=True)
    for category in CATEGORIES:
        for seed in SEEDS:
            subprocess.run([sys.executable, '-B', str(scripts / 'intervention.py'), *search_inputs,
                            '--category', category, '--seed', str(seed), '--trace',
                            '--out', str(slots / category / str(seed))], check=True)
    subprocess.run([sys.executable, '-B', str(scripts / 'reduce_intervention.py'),
                    '--input', str(slots), '--out', str(aggregates / 'intervention')], check=True)


def execute(stage, args):
    if stage == 'compile':
        compile_trainer(args.work, args.cxx)
    elif stage == 'prepare':
        from split import prepare
        for category in args.categories:
            prepare(category, args.raw_dir, args.work)
    elif stage == 'search' and args.original_timing:
        original_search(args)
    elif stage in ('train', 'exact', 'search', 'rank'):
        for category in args.categories:
            for seed in args.seeds:
                case_stage(stage, args, category, seed)
    elif stage == 'degree':
        import reviewer_degree
        reviewer_degree.run(args.work, args.results/'search', args.results/'analysis')
    elif stage == 'graph':
        import hnsw_indegree
        from search import csv_write
        out = args.results/'analysis'
        out.mkdir(parents=True, exist_ok=True)
        csv_write(out/'hnsw_indegree.csv', hnsw_indegree.measure(args.work, args.results/'search'))
    elif stage == 'cutoff':
        import cutoff
        cutoff.run(args.work, args.results)
    elif stage == 'timing':
        import balanced_latency
        balanced_latency.run(args.work, args.results, args.results/'balanced_latency')
    elif stage == 'link-study':
        run_link_study(args)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('stage', choices=(*STAGES, 'all'))
    p.add_argument('--work', required=True, type=Path, help='Category split and fitted-model root')
    p.add_argument('--results', required=True, type=Path, help='Search and aggregate output root')
    p.add_argument('--raw-dir', type=Path, help='Four original <category>.csv.gz files; required for prepare/all')
    p.add_argument('--category', choices=CATEGORIES, help='Restrict a per-category stage; default all four')
    p.add_argument('--seed', type=int, choices=SEEDS, help='Restrict a per-model stage; default all three')
    p.add_argument('--cxx', default='g++')
    p.add_argument('--trainer', type=Path, help='Existing original Adam trainer for the train stage')
    p.add_argument('--original-timing', action='store_true',
                   help='Run the original four-category concurrent search benchmark (all or search)')
    args = p.parse_args()
    if args.stage in ('prepare','all') and args.raw_dir is None:
        p.error('prepare/all requires --raw-dir')
    if args.stage in ('all','degree','graph','cutoff','timing','compile','link-study') and (args.category or args.seed):
        p.error('This stage requires its complete design; omit --category and --seed')
    if args.stage == 'prepare' and args.seed:
        p.error('The train/validation/test split is shared across model seeds')
    if args.original_timing:
        if args.stage not in ('all','search') or args.category or args.seed:
            p.error('--original-timing requires all four categories and three seeds, with all or search')
        try:
            args.timing_cpus = timing_cores()
        except (AttributeError, OSError, ValueError) as exc:
            p.error(f'Original timing requires Linux CPU affinity and readable core topology: {exc}')
    args.work = args.work.resolve()
    args.results = args.results.resolve()
    if args.trainer:
        args.trainer = args.trainer.resolve()
    args.categories = (args.category,) if args.category else CATEGORIES
    args.seeds = (args.seed,) if args.seed else SEEDS
    for name in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','BLIS_NUM_THREADS','NUMEXPR_NUM_THREADS'):
        os.environ[name] = '1'
    os.environ['OMP_DYNAMIC'] = 'FALSE'
    for stage in STAGES if args.stage == 'all' else (args.stage,):
        writes_model = stage in ('compile','prepare','train','exact')
        with lock(args.work if writes_model else args.results):
            execute(stage,args)


if __name__ == '__main__':
    main()
