"""Build the integrated report and the one-page summary from the bundled results and fonts."""
import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

from report import full_report, one_page_summary
from report.data import DATA, report_inputs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DATA,
                        help="Directory containing the report CSV data (default: bundled data)")
    parser.add_argument("--output-dir", type=Path, default=Path(__file__).resolve().parent / "results",
                        help="Output directory for the two PDFs (default: results/)")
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
