#!/usr/bin/env python3
"""Finalize a completed GSDS census with scheduler evidence and an independent audit."""
import argparse
import csv
import datetime as dt
import fcntl
import io
import json
from pathlib import Path
import subprocess

from run import save_json, storage
from report import regenerate
from audit_results import audit


def finalize(root):
    root = Path(root).resolve()
    lock = (root / '.run.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    manifest = json.loads((root / 'manifest.json').read_text())
    if not manifest.get('all_completed') or any(
            e.get('status') != 'completed' for e in manifest['categories'].values()):
        raise RuntimeError('Finalization requires every target category to be completed')
    if any(run.get('status') == 'running' for run in manifest.get('runs', [])):
        raise RuntimeError('A census invocation is still marked running')
    job_ids = sorted({str(run.get('scheduler_job_id') or
                          run.get('environment', {}).get('slurm', {}).get('SLURM_JOB_ID'))
                      for run in manifest.get('runs', [])} - {'None'})
    if not job_ids:
        raise RuntimeError('No recorded GSDS Slurm job IDs')
    command = ['sacct', '-j', ','.join(job_ids), '--parsable2', '--units=K',
               '--format=JobID,JobName,State,ExitCode,ElapsedRaw,MaxRSS,AllocCPUS,ReqMem,NodeList,Start,End']
    accounting = subprocess.check_output(command, text=True)
    rows = list(csv.DictReader(io.StringIO(accounting), delimiter='|'))
    for run in manifest['runs']:
        job_id = str(run.get('scheduler_job_id') or
                     run.get('environment', {}).get('slurm', {}).get('SLURM_JOB_ID'))
        job = next((row for row in rows if row['JobID'] == job_id), None)
        if job is None:
            raise RuntimeError(f'Scheduler accounting unavailable for {job_id}')
        if job['State'] in {'RUNNING', 'PENDING', 'COMPLETING'}:
            raise RuntimeError(f'Slurm job {job_id} has not finished')
        peaks = [float(row['MaxRSS'].removesuffix('K')) for row in rows
                 if row['JobID'].startswith(job_id + '.') and row['MaxRSS']]
        if not peaks:
            raise RuntimeError(f'Scheduler peak RSS unavailable for {job_id}')
        run.update(scheduler_job_id=job_id, scheduler_state=job['State'],
                   scheduler_exit_code=job['ExitCode'],
                   scheduler_elapsed_seconds=int(job['ElapsedRaw']),
                   scheduler_max_rss_kib=max(peaks),
                   scheduler_accounting='evidence/slurm_final_accounting.psv')
    (root / 'evidence' / 'slurm_final_accounting.psv').write_text(accounting)
    manifest['finalization'] = {
        'started_at': dt.datetime.now(dt.timezone.utc).isoformat(),
        'scheduler_accounting_command': command,
        'census_timer_scope': 'Sum of actual census orchestrator invocations; final report regeneration and saved-result audit are separate postprocessing.',
        'storage_scope': 'Regular-file byte snapshot before final report/audit regeneration, excluding virtual environment and bytecode caches.',
        'saved_results_audit': 'evidence/final_results_audit.json',
    }
    manifest['storage'] = storage(root)
    manifest['storage']['total_regular_file_bytes_including_environment'] = sum(
        path.stat().st_size for path in root.rglob('*')
        if path.is_file() and not path.is_symlink())
    save_json(root / 'manifest.json', manifest)
    regenerate(root)
    result = audit(root)
    regenerate(root)
    print(json.dumps({key: result[key] for key in
                      ('status', 'checks_run', 'checks_passed', 'checks_failed', 'elapsed_seconds')}, indent=2))
    if result['status'] != 'passed':
        raise RuntimeError('Final independent audit failed; inspect evidence/final_results_audit.json')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path(__file__).resolve().parents[1])
    finalize(parser.parse_args().root)
