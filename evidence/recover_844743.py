"""Record the deliberate downloader restart using GSDS scheduler measurements."""
import csv
import datetime as dt
import json
from pathlib import Path
from zoneinfo import ZoneInfo

root = Path(__file__).resolve().parents[1]
path = root / 'manifest.json'
manifest = json.loads(path.read_text())
rows = list(csv.DictReader((root / 'evidence/slurm_844743_cancelled.psv').open(), delimiter='|'))
job = next(r for r in rows if r['JobID'] == '844743')
step = next(r for r in rows if r['JobID'] == '844743.batch')
end = dt.datetime.fromisoformat(job['End']).replace(tzinfo=ZoneInfo('Asia/Seoul')).astimezone(dt.timezone.utc)
run = manifest['runs'][0]
if run.get('recovery_note'):
    raise RuntimeError('Recovery already recorded')
elapsed = (end - dt.datetime.fromisoformat(run['started_at'])).total_seconds()
run.update(status='interrupted', finished_at=end.isoformat(), elapsed_seconds=elapsed,
           scheduler_job_id='844743', scheduler_elapsed_seconds=int(job['ElapsedRaw']),
           scheduler_max_rss_kib=int(step['MaxRSS'].removesuffix('K')),
           elapsed_time_source='Scheduler cancellation end minus orchestrator start timestamp',
           recovery_note='Deliberate restart to use verified parallel byte-range download and updated single-run batch script. Completed category results and worker/config hashes unchanged.')
for entry in manifest['categories'].values():
    if entry['status'] in ('running', 'downloading'):
        entry['status'] = 'interrupted'
        entry['finished_at'] = end.isoformat()
        entry['total_seconds'] = (end - dt.datetime.fromisoformat(entry['started_at'])).total_seconds()
        if entry.get('source'):
            entry['processing_seconds'] = max(0, (end - dt.datetime.fromisoformat(entry['source']['downloaded_at'])).total_seconds())
        entry['interruption_reason'] = run['recovery_note']
manifest['elapsed_seconds'] = elapsed
manifest['updated_at'] = end.isoformat()
temporary = path.with_suffix('.json.tmp')
temporary.write_text(json.dumps(manifest, indent=2) + '\n')
temporary.replace(path)
print('Recovered measured interrupted runtime:', elapsed, 'seconds')
