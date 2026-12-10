#!/usr/bin/env bash
set -euo pipefail
test "$(hostname -s)" = "${SLURMD_NODENAME:?}" && test -n "${SLURM_JOB_ID:?}" && test -n "${SLURM_STEP_ID:?}" || exit 1
echo "host=$(hostname -s) job=$SLURM_JOB_ID step=$SLURM_STEP_ID"
cats=(Health_and_Household Toys_and_Games Patio_Lawn_and_Garden Arts_Crafts_and_Sewing)
catname=${cats[$SLURM_ARRAY_TASK_ID]}
dir="$PWD/runs/fixed-reference-20261207/$catname/raw"
mkdir -p "$dir"; cd "$dir"
python3 - "$catname" <<'PY'
import concurrent.futures, gzip, hashlib, json, os, pathlib, shutil, subprocess, sys, tempfile
cat = sys.argv[1]
name = f'meta_{cat}.jsonl'
url = f'https://huggingface.co/datasets/McAuley-Lab/Amazon-Reviews-2023/resolve/main/raw/meta_categories/{name}'
headers = subprocess.check_output(['curl','-fsSI','--retry','3',url],text=True)
meta = dict((k.lower(),v.strip()) for k,v in (line.split(':',1) for line in headers.splitlines() if ':' in line))
rev = meta['x-repo-commit']
url = url.replace('/main/',f'/{rev}/')
size = int(meta['x-linked-size'])
digest = meta['x-linked-etag'].strip('"')
print(name,rev,size,digest,flush=True)
piece = 32*1024*1024
with tempfile.TemporaryDirectory(dir='.') as tmp:
    def download(start):
        end = min(start+piece,size)-1
        p = pathlib.Path(tmp)/str(start)
        subprocess.run(['curl','-fsSL','--retry','3','--max-time','240','--range',f'{start}-{end}',url+f'?chunk_start={start}','-o',str(p)],check=True)
        if p.stat().st_size != end-start+1: raise ValueError(f'Range {start}-{end} size mismatch')
        return p
    h = hashlib.sha256()
    out = pathlib.Path(tmp)/'meta.gz'
    with concurrent.futures.ThreadPoolExecutor(8) as ex, gzip.open(out,'wb',compresslevel=1) as wr:
        for p in ex.map(download,range(0,size,piece)):
            with p.open('rb') as f:
                while chunk := f.read(1024*1024):
                    wr.write(chunk)
                    h.update(chunk)
            p.unlink()
    if h.hexdigest() != digest: raise ValueError('Raw metadata differs from publisher digest')
    out.replace(name+'.gz')
pathlib.Path(name+'.source.json').write_text(json.dumps(dict(url=url,revision=rev,uncompressed_size=size,sha256=digest),indent=2))
print('verified',cat,flush=True)
PY
