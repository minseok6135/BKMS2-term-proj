"""Render order-sensitivity evidence separately from the full-cohort latency benchmark."""

import math
from .data import LABELS as CATEGORIES, read_csv
from .sweep_charts import SweepChart


ARMS = ('Exact', 'Popularity', '10', '20', '40', '80', '160', '320', '480')
WIDTHS = ARMS[2:]


def balanced_results():
    path = 'balanced_latency.csv'
    values = {}
    expected = {(seed, repeat): 288 for seed in ('42', '43', '44') for repeat in ('1', '2', '3')}
    expected.update({(seed, 'all'): 864 for seed in ('42', '43', '44')})
    expected['all', 'all'] = 2592
    for row in read_csv(path):
        cat, seed, repeat, arm = (row[k] for k in ('category', 'seed', 'timed_pass', 'arm'))
        key = cat, seed, repeat, arm
        ms = float(row['p95_ms'])
        if (cat not in CATEGORIES or arm not in ARMS or key in values or (seed, repeat) not in expected
                or int(row['users_in_panel']) != 288 or int(row['query_timings']) != expected[seed, repeat]
                or not math.isfinite(ms) or not 0 < float(row['p50_ms']) <= ms):
            raise ValueError(f'Invalid balanced timing aggregate: {key}')
        values[key] = ms
    if len(values) != len(CATEGORIES) * len(ARMS) * len(expected):
        raise ValueError(f'Incomplete balanced timing benchmark at {path}')
    return values


def pooled_range(values, arm):
    times = [values[c, 'all', 'all', arm] for c in CATEGORIES]
    return f'{min(times):.3f}–{max(times):.3f}'


def balanced_trends(values):
    passes = [(str(seed), str(rep)) for seed in (42, 43, 44) for rep in (1, 2, 3)]
    adjacent = list(zip(WIDTHS, WIDTHS[1:]))
    def increases(category, seed, rep):
        return sum(values[category, seed, rep, a] < values[category, seed, rep, b] for a, b in adjacent)

    monotone = sum(increases(category, 'all', 'all') == len(adjacent) for category in CATEGORIES)
    steps = sum(increases(category, s, r) for category in CATEGORIES for s, r in passes)
    def ordered(category, seed, rep):
        pop, fixed, exact = (values[category, seed, rep, arm] for arm in ('Popularity', '160', 'Exact'))
        return pop < fixed < exact

    pooled_exceptions = [label for c,label in CATEGORIES.items() if not ordered(c,'all','all')]
    case_exceptions = [(label, sum(not ordered(c,s,r) for s,r in passes)) for c,label in CATEGORIES.items()]
    return monotone, steps, pooled_exceptions, [(label, n) for label,n in case_exceptions if n]


def full_cohort_blocks():
    archived = [r for r in read_csv('timing_robustness.csv') if r['protocol'] == 'filtered'
                and r['protocol_order'] == 'all' and r['test_pass'] != 'pooled']
    keys = {(r['category'], r['model_seed'], r['test_pass']) for r in archived}
    expected = {(c,str(s),str(p)) for c in CATEGORIES for s in (42,43,44) for p in (1,2,3)}
    if keys != expected or len(archived) != 36 or any(r['fixed_ef'] != '160' or int(r['measured_queries']) != 8000 for r in archived):
        raise ValueError('Unexpected fixed-breadth timing cases')
    speedups = [float(r['fixed_p95_speedup_vs_exact']) for r in archived]
    both_lower = sum(all(float(r[f'fixed_{q}_speedup_vs_exact']) > 1 for q in ('p50','p95')) for r in archived)
    return [
        ('h', 'Latency by training seed and repeat'),
        ('p', f'We used width 160 on 8,000 test users per category. In {both_lower} of {len(archived)} category–seed–repeat combinations (four categories, three seeds, three runs), HNSW p50 and p95 were both lower than Exact. Exact p95 was {min(speedups):.2f}–{max(speedups):.2f} times HNSW p95.'),
        ('note', 'Source: timing_robustness.csv. Each ratio compares p95 within a category, training seed, and repeat.'),
    ]


def balanced_page():
    values = balanced_results()
    monotone, steps, pooled_exceptions, case_exceptions = balanced_trends(values)
    ordered = 36 - sum(n for _,n in case_exceptions)
    chart = SweepChart(
        tuple(map(int, WIDTHS)),
        tuple((label, tuple(values[cat, 'all', 'all', arm] for arm in WIDTHS)) for cat, label in CATEGORIES.items()),
        (0, 0.5, 1, 1.5, 2), "HNSW p95 latency (ms)", ".3f", "ms",
    )
    return 'Latency with Balanced Execution Order', [
        ('p', 'We selected 288 test users per category, using the same test panel for three training seeds. After warming up with 200 validation users, we measured each category in turn on one CPU core of a shared node. '
              'Each user ran popularity, Exact, and seven HNSW widths. Within each repeat, each method appeared 32 times in each of the nine positions. Each ordered pair of consecutive methods also appeared 32 times.'),
        ('h', 'HNSW p95 latency by search width'),
        ('chart', chart),
        ('note', 'The horizontal axis is the search width (log scale), and the vertical axis is p95 in ms with previously reviewed items excluded. '
                 'Each point is the 95th percentile of 2,592 observations (288 users × three seeds × three repeats) for one category and width. '
                 f"The hollow marker for Health gives {values['Health_and_Household','all','all','160']:.3f} ms at width 160."),
        ('p', f'HNSW p95 rose with each width increase in all {monotone} categories. Comparing the six adjacent width pairs by category, seed, and repeat, the wider run had higher p95 in {steps} of 216 comparisons.'),
        ('h', 'Three recommendation methods on the same users'),
        ('p', f'At width 160, popularity had the lowest pooled p95 in {4-len(pooled_exceptions)} categories ({pooled_range(values,"Popularity")} ms), followed by HNSW ({pooled_range(values,"160")} ms) and Exact ({pooled_range(values,"Exact")} ms). This ordering appears in {ordered} of the 36 seed and repeat comparisons.'),
        ('note', 'Source: balanced_latency.csv.'),
    ]
