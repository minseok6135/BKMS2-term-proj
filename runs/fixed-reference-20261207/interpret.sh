#!/usr/bin/env bash
set -euo pipefail
test "$(hostname -s)" = "${SLURMD_NODENAME:?}" && test -n "${SLURM_JOB_ID:?}" && test -n "${SLURM_STEP_ID:?}" || exit 1
echo "host=$(hostname -s) job=$SLURM_JOB_ID step=$SLURM_STEP_ID"
export OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
.venv/bin/python - <<'PY'
import csv
from pathlib import Path
import numpy as np
def rows(f):
    with Path(f).open() as s: return list(csv.DictReader(s))
root=Path('data/fixed_score_graph')
rec=rows(root/'recovery.csv')
hits=rows(root/'future_hits.csv')
archive=rows('data/hnsw_exact_reference_by_seed.csv')
hnsw=rows('data/hnsw_hybrid_build.csv')
cats=sorted(set(r['category'] for r in rec))
assert len(cats)==4 and len(rec)==48 and len(hits)==36
for cat in cats:
    print(cat)
    for g in ['rare','common','all']:
        r=next(r for r in rec if (r['category'],r['seed'],r['group'])==(cat,'pooled',g))
        print(g,*[round(float(r[k]),3) for k in ('original_pct','hybrid_pct','change_pp','low95_pp','high95_pp')])
for g in ['rare','common','all']:
    rr=[r for r in rec if r['seed']=='pooled' and r['group']==g]
    print('cat mean',g,*[round(np.mean([float(r[k]) for r in rr]),3) for k in ('original_pct','hybrid_pct','change_pp')])
bykey={(r['category'],r['seed'],r['group']):r for r in rec}
matched=reverse=0
for r in archive:
    if r['arm']!='hybrid_hnsw':continue
    a,b=(bykey[r['category'],r['seed'],g] for g in ('rare','common'))
    reverse+=float(a['original_pct'])<float(b['original_pct']) and float(a['hybrid_pct'])>float(b['hybrid_pct'])
    matched+=all(int(r[f'exact_{g}_slots'])==int(new['exact_slots']) and int(r[f'recovered_{g}_slots'])==int(new['hybrid_recovered']) for g,new in [('rare',a),('common',b)])
print('reversals',reverse,'archived count matches',matched,'of 12')
for arm in ['exact','original_graph','hybrid_graph']:
    part=[r for r in hits if r['arm']==arm]
    print('sum category hits/run',arm,*[sum(int(r[key]) for r in part)/3 for key in ('rare_hits','future_hits')])
for cat in cats:
    for arm,prior in [('original_graph','search_only'),('hybrid_graph','build_and_search')]:
        v=sum(int(r['future_hits']) for r in hits if r['category']==cat and r['arm']==arm)/3
        w=float(next(r for r in hnsw if r['scope']==cat and r['arm']==prior)['total_hits'])
        print('recomputed/published hits',cat,arm,round(v,3),round(w,3))
PY
