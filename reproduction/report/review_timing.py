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
        ('h', '시드와 반복별로 비교한 응답 시간'),
        ('p', f'카테고리별 테스트 사용자 8,000명에게 탐색 폭 160을 적용했다. 네 카테고리에서 세 시드로 세 번씩 측정한 {len(archived)}개 조합 중 {both_lower}개에서 HNSW의 p50과 p95가 모두 Exact보다 짧았다. 개별 조합에서 Exact p95는 HNSW p95의 {min(speedups):.2f}~{max(speedups):.2f}배였다.'),
        ('note', '자료  timing_robustness.csv. 각 배수는 같은 카테고리·학습 시드·측정 반복에서 구한 두 p95의 비율이다.'),
    ]


def balanced_page():
    values = balanced_results()
    monotone, steps, pooled_exceptions, case_exceptions = balanced_trends(values)
    ordered = 36 - sum(n for _,n in case_exceptions)
    chart = SweepChart(
        tuple(map(int, WIDTHS)),
        tuple((label, tuple(values[cat, 'all', 'all', arm] for arm in WIDTHS)) for cat, label in CATEGORIES.items()),
        (0, 0.5, 1, 1.5, 2), "HNSW 응답 시간 p95 (ms)", ".3f", "ms",
    )
    return '실행 순서를 고르게 배정했을 때의 응답 시간', [
        ('p', '카테고리마다 테스트 사용자 288명을 뽑아 세 학습 시드에 같은 표본을 썼다. 검증 사용자 200명으로 예열한 뒤, 공유 노드의 CPU 코어 하나에서 네 카테고리를 차례로 측정했다. '
              '같은 사용자가 인기순, Exact, HNSW 탐색 폭 7개를 모두 거쳤다. 한 반복에서 각 방법은 아홉 실행 위치에 32번씩 배정됐고, 두 방법이 연이어 실행되는 순서쌍도 각각 32번 등장했다.'),
        ('h', '탐색 폭별 HNSW 응답 시간 · p95(ms)'),
        ('chart', chart),
        ('note', '가로축은 탐색 폭(로그 눈금), 세로축은 과거 리뷰 상품을 제외한 HNSW 응답 시간의 p95(ms)다. '
                 '한 점은 같은 카테고리·폭에서 측정한 2,592건(288명 × 세 시드 × 3회 반복)의 95백분위다. '
                 f"Health의 빈 원은 폭 160에서 p95가 {values['Health_and_Household','all','all','160']:.3f}ms였음을 뜻한다."),
        ('p', f'{monotone}개 카테고리 모두 탐색 폭을 한 단계 넓힐 때마다 HNSW의 p95가 늘었다. 인접한 탐색 폭 6쌍을 카테고리·시드·반복별로 비교해도 216건 중 {steps}건에서 더 넓은 폭의 p95가 길었다.'),
        ('h', '같은 사용자의 세 추천 방법 비교'),
        ('p', f'탐색 폭 160에서 {4-len(pooled_exceptions)}곳 모두 p95가 가장 짧은 방법은 인기순({pooled_range(values,"Popularity")}ms)이었다. HNSW({pooled_range(values,"160")}ms)가 그다음이었고 Exact({pooled_range(values,"Exact")}ms)가 가장 오래 걸렸다. 시드와 반복을 나눈 36개 조합 중 {ordered}개에서 같은 순서였다.'),
        ('note', '자료  balanced_latency.csv.'),
    ]
