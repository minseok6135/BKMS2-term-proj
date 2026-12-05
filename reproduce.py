"""원자료에서 보고서 실험을 실행하고 재측정 집계와 원 제출 PDF를 저장한다."""
import argparse
from contextlib import contextmanager
import fcntl
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory


ROOT = Path(__file__).resolve().parent
EXPERIMENT = ROOT / "실험"
STAGES = ("inputs", "census", "main", "pilot", "popularity", "history", "aggregate", "report")


@contextmanager
def run_lock(directory):
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / ".experiment.lock").open("a") as stream:
        try:
            fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit(f"같은 실행 폴더를 사용 중입니다. {directory}")
        yield


def run(args):
    raw, base = args.raw_dir.resolve(), args.run_dir.resolve()
    work, results = base / "work", base / "results"
    tables, pdfs = base / "report_data", base / "submitted_pdf"
    stages = STAGES[STAGES.index(args.from_stage):]
    if "aggregate" in stages and tables.exists():
        raise SystemExit(f"이미 집계가 있습니다. {tables}\n다시 실험하려면 새 --run-dir를 사용하세요.")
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
            print(f"원자료 재실행 집계 및 원 측정과의 대조표: {tables}", flush=True)
        elif stage == "report":
            measured_pdf = base / "재실행_실험결과.pdf"
            execute(ROOT / "render_measurements.py", "--data-dir", tables, "--output", measured_pdf,
                    python=args.pdf_python)
            execute(ROOT / "build_reports.py", "--data-dir", ROOT / "data", "--output-dir", pdfs,
                    python=args.pdf_python)
            execute(ROOT / "verify_reports.py", pdfs, python=args.pdf_python)
            print(f"원 제출본의 실측 집계로 검증한 통합 보고서와 한 장 요약: {pdfs}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-dir", type=Path, default=ROOT / "raw", help="33개 공식 리뷰 CSV.GZ 폴더")
    parser.add_argument("--run-dir", type=Path, default=ROOT / "runs", help="모델·재측정 집계·PDF 저장 폴더")
    parser.add_argument("--download", action="store_true", help="빠진 공식 원자료를 다운로드 (기본은 로컬 검증)")
    parser.add_argument("--from-stage", choices=STAGES, default=STAGES[0],
                        help="같은 실행에서 앞 단계가 완료된 경우 시작할 단계")
    parser.add_argument("--pdf-python", default=sys.executable, help="ReportLab 3.6.8이 설치된 Python 실행 파일")
    args = parser.parse_args()
    if args.download and args.from_stage != "inputs":
        parser.error("--download는 inputs 단계부터 실행할 때 사용하세요.")
    with run_lock(args.run_dir.resolve()):
        run(args)


if __name__ == "__main__":
    main()
