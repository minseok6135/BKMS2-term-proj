"""Check the generated English PDFs against the recorded SHA-256 digests."""
import argparse
from hashlib import sha256
from pathlib import Path
import re

from report.data import REPORT_FILENAME, SUMMARY_FILENAME


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="Directory containing the two PDFs")
    args = parser.parse_args()
    manifest = Path(__file__).with_name("pdf.sha256")
    expected = {}
    for line in manifest.read_text(encoding="utf-8").splitlines():
        digest, separator, name = line.partition("  ")
        if (not separator or not re.fullmatch(r"[0-9a-f]{64}", digest)
                or name not in (REPORT_FILENAME, SUMMARY_FILENAME) or name in expected):
            parser.exit(1, "Invalid digest or filename in pdf.sha256.\n")
        expected[name] = digest
    if len(expected) != 2:
        parser.exit(1, "pdf.sha256 must list the integrated report and the one-page summary once each.\n")
    failed = False
    for name, digest in expected.items():
        path = args.directory / name
        matches = path.is_file() and sha256(path.read_bytes()).hexdigest() == digest
        print(f"{'MATCH' if matches else 'DIFFERENT OR MISSING'}  {name}")
        failed |= not matches
    raise SystemExit(int(failed))


if __name__ == "__main__":
    main()
