"""동봉한 실험 집계와 글꼴로 통합 보고서와 한 장 요약 PDF를 생성한다."""
import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

from report import full_report, one_page_summary
from report.data import DATA, report_inputs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DATA,
                        help="PDF 원고의 근거를 재현한 CSV 디렉터리 (기본값: 동봉한 data)")
    parser.add_argument("--output-dir", type=Path, default=Path(__file__).resolve().parent / "결과",
                        help="두 PDF를 저장할 폴더 (기본값: 저장소의 결과/)")
    args = parser.parse_args()
    destination = args.output_dir.resolve()
    destination.mkdir(parents=True, exist_ok=True)
    try:
        with report_inputs(args.data_dir), TemporaryDirectory(dir=destination) as scratch:
            files = [module.build(Path(scratch)) for module in (full_report, one_page_summary)]
            for pdf in files:
                output = destination / pdf.name
                pdf.replace(output)
                print(output)
    except ValueError as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
