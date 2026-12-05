"""동봉한 실험 집계와 글꼴로 통합 보고서와 한 장 요약 PDF를 생성한다."""
import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

from report import full_report, one_page_summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path(__file__).resolve().parent.parent,
                        help="두 PDF를 저장할 폴더 (기본값: 제출코드 폴더의 상위 경로)")
    args = parser.parse_args()
    destination = args.output_dir.resolve()
    destination.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=destination) as scratch:
        files = [module.build(Path(scratch)) for module in (full_report, one_page_summary)]
        for pdf in files:
            output = destination / pdf.name
            pdf.replace(output)
            print(output)


if __name__ == "__main__":
    main()
