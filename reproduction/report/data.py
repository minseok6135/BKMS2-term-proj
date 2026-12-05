"""한국어 보고서가 사용하는 카테고리 순서와 집계 CSV."""
import csv
from pathlib import Path

DATA = Path(__file__).resolve().parents[1] / "data"
REPORT_FILENAME = "BKMS2_통합_실험보고서.pdf"
SUMMARY_FILENAME = "BKMS2_한장_요약.pdf"
LABELS = {
    "Health_and_Household": "Health",
    "Toys_and_Games": "Toys",
    "Patio_Lawn_and_Garden": "Patio",
    "Arts_Crafts_and_Sewing": "Arts",
}


def read_csv(name):
    with (DATA / name).open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))
