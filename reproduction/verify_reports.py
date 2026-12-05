"""생성한 국문 PDF 두 개를 제출본의 SHA-256과 비교한다."""
import argparse
from hashlib import sha256
from pathlib import Path
import re

from report.data import REPORT_FILENAME, SUMMARY_FILENAME


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="확인할 두 PDF가 있는 폴더")
    args = parser.parse_args()
    manifest = Path(__file__).with_name("pdf.sha256")
    expected = {}
    for line in manifest.read_text(encoding="utf-8").splitlines():
        digest, separator, name = line.partition("  ")
        if (not separator or not re.fullmatch(r"[0-9a-f]{64}", digest)
                or name not in (REPORT_FILENAME, SUMMARY_FILENAME) or name in expected):
            parser.exit(1, "pdf.sha256의 해시 또는 파일 이름을 확인하세요.\n")
        expected[name] = digest
    if len(expected) != 2:
        parser.exit(1, "pdf.sha256에 통합 보고서와 한 장 요약이 각각 한 번씩 있어야 합니다.\n")
    failed = False
    for name, digest in expected.items():
        path = args.directory / name
        matches = path.is_file() and sha256(path.read_bytes()).hexdigest() == digest
        print(f"{'일치' if matches else '다름 또는 파일 없음'}  {name}")
        failed |= not matches
    raise SystemExit(int(failed))


if __name__ == "__main__":
    main()
