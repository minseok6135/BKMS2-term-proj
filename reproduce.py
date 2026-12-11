"""Rerun the report experiments from the source data and save the aggregates and reference PDFs."""
import argparse
from contextlib import contextmanager
import fcntl
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory


ROOT = Path(__file__).resolve().parent
EXPERIMENT = ROOT / "experiments"
STAGES = ("inputs", "census", "main", "pilot", "popularity", "history", "aggregate", "report")


@contextmanager
def run_lock(directory):
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / ".experiment.lock").open("a") as stream:
        try:
            fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit(f"The run directory is already in use: {directory}")
        yield


def run(args):
    raw, base = args.raw_dir.resolve(), args.run_dir.resolve()
    work, results = base / "work", base / "results"
    tables, pdfs = base / "report_data", base / "submitted_pdf"
    stages = STAGES[STAGES.index(args.from_stage):]
    if "aggregate" in stages and tables.exists():
        raise SystemExit(f"Aggregates already exist: {tables}\nUse a new --run-dir to rerun the experiments.")
    threads = dict.fromkeys(("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS",
                             "BLIS_NUM_THREADS", "NUMEXPR_NUM_THREADS"), "1")
    env = {**os.environ, **threads, "OMP_DYNAMIC": "FALSE"}

    def execute(script, *arguments, python=sys.executable):
        subprocess.run([python, "-B", script, *map(str, arguments)], check=True, cwd=ROOT, env=env)

    def historical(task):
        execute(EXPERIMENT / "historical.py", task, "--raw-dir", raw, "--work", work,
                "--out", results / "historical")

    for stage in stages:
        print(f"[{STAGES.index(stage)+1}/{len(STAGES)}] {stage}", flush=True)
        if stage == "inputs":
            options = [] if args.download else ["--verify-only"]
            execute(EXPERIMENT / "fetch_sources.py", "--raw-dir", raw, *options)
        elif stage == "census":
            historical("census")
        elif stage == "main":
            execute(EXPERIMENT / "pipeline.py", "all", "--original-timing",
                    "--raw-dir", raw, "--work", work, "--results", results)
        elif stage == "pilot":
            historical("pilot")
            historical("reconcile")
        elif stage == "popularity":
            execute(EXPERIMENT / "popularity.py", "--work", work, "--out", results)
            execute(EXPERIMENT / "time_popularity.py", "--work", work, "--ranks", results / "ranking",
                    "--out", results / "popularity_time.csv")
        elif stage == "history":
            from report.data import LABELS
            history = EXPERIMENT / "history.py"
            out = results / "history"
            for category in LABELS:
                execute(history, "prepare", "--raw", raw, "--work", work, "--category", category, "--out", out)
                for seed in (42, 43, 44):
                    execute(history, "fit", "--category", category, "--seed", seed,
                            "--trainer", work / "bin/train", "--out", out)
            execute(history, "summarize", "--out", out)
        elif stage == "aggregate":
            with TemporaryDirectory(dir=base, prefix=".aggregate-") as scratch:
                output = Path(scratch) / "data"
                execute(EXPERIMENT / "report_results.py", "--work", work, "--results", results,
                        "--out", output, "--complete", "--reference", ROOT / "data")
                output.rename(tables)
            print(f"Recomputed aggregates and comparison with archived measurements: {tables}", flush=True)
        elif stage == "report":
            measured_pdf = base / "Recomputed_Experiment_Results.pdf"
            execute(ROOT / "render_measurements.py", "--data-dir", tables, "--output", measured_pdf,
                    python=args.pdf_python)
            execute(ROOT / "build_reports.py", "--data-dir", ROOT / "data", "--output-dir", pdfs,
                    python=args.pdf_python)
            execute(ROOT / "verify_reports.py", pdfs, python=args.pdf_python)
            print(f"Integrated report and one-page summary verified against the archived reference PDFs: {pdfs}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-dir", type=Path, default=ROOT / "raw", help="Directory containing the 33 official review .csv.gz files")
    parser.add_argument("--run-dir", type=Path, default=ROOT / "runs", help="Output directory for the models, recomputed aggregates, and PDFs")
    parser.add_argument("--download", action="store_true", help="Download missing official source files (default: verify local files)")
    parser.add_argument("--from-stage", choices=STAGES, default=STAGES[0],
                        help="Stage to resume from when earlier stages have completed in this run")
    parser.add_argument("--pdf-python", default=sys.executable, help="Python executable with ReportLab 3.6.8 installed")
    args = parser.parse_args()
    if args.download and args.from_stage != "inputs":
        parser.error("--download requires starting at the inputs stage.")
    with run_lock(args.run_dir.resolve()):
        run(args)


if __name__ == "__main__":
    main()
