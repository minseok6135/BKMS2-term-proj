"""한국어 보고서가 사용하는 카테고리 순서와 집계 CSV."""
import csv
from contextlib import contextmanager
from contextvars import ContextVar
from math import isclose
from pathlib import Path

DATA = Path(__file__).resolve().parents[1] / "data"
_checked_tables = ContextVar("report_checked_tables", default=None)
REPORT_FILENAME = "BKMS2_통합_실험보고서.pdf"
SUMMARY_FILENAME = "BKMS2_한장_요약.pdf"
LABELS = {
    "Health_and_Household": "Health",
    "Toys_and_Games": "Toys",
    "Patio_Lawn_and_Garden": "Patio",
    "Arts_Crafts_and_Sewing": "Arts",
}


def _rows(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        header = reader.fieldnames
        if not header or len(set(header)) != len(header) or "" in header:
            raise ValueError(f"CSV 열 이름을 확인하세요: {path}")
        rows = list(reader)
    if any(None in row or None in row.values() for row in rows):
        raise ValueError(f"CSV 행의 열 수가 다릅니다: {path}")
    return rows


def read_csv(name):
    tables = _checked_tables.get()
    return _rows(DATA / name) if tables is None else tables[name]


def _cell(value):
    try:
        return (0, float(value))
    except ValueError:
        return (1, value)


def _ordered_measurements(original, measured):
    """Check numeric values and retain the manuscript's row order for labels and tables."""
    if len(original) != len(measured):
        return None
    if not original:
        return []
    columns = tuple(original[0])
    if set(columns) != set(measured[0]):
        return None
    def order_key(row):
        return tuple(_cell(row[c]) for c in columns)
    ordered = [None] * len(original)
    for index, actual in zip(sorted(range(len(original)), key=lambda i: order_key(original[i])),
                             sorted(measured, key=order_key)):
        for field in columns:
            kind, a = _cell(original[index][field])
            other, b = _cell(actual[field])
            if kind != other:
                return None
            equal = a == b if kind else isclose(a, b, rel_tol=1e-10, abs_tol=1e-12)
            if not equal:
                return None
        ordered[index] = actual
    return ordered


@contextmanager
def report_inputs(directory):
    """The fixed manuscript can be typeset when its published evidence is reproduced."""
    directory = Path(directory).resolve()
    tables = None
    if directory != DATA:
        tables = {}
        for archived in sorted(DATA.rglob("*.csv")):
            name = archived.relative_to(DATA)
            candidate = directory / name
            if not candidate.is_file():
                raise ValueError(f"보고서 입력이 없습니다: {candidate}")
            rows = _ordered_measurements(_rows(archived), _rows(candidate))
            if rows is None:
                raise ValueError(f"{name}의 측정값이 제출 원고의 근거와 다릅니다. 새 실행의 차이는 "
                                 "report_results.py --reference로 생성한 comparison.csv에서 확인하세요. "
                                 "제출 원고는 동봉된 data로 재현할 수 있습니다.")
            tables[name.as_posix()] = rows
    token = _checked_tables.set(tables)
    try:
        yield
    finally:
        _checked_tables.reset(token)


def link_findings():
    """연결 구간을 맞춘 관찰 결과와 동일 질의의 대조·표적 차단 결과."""
    obs = {r["method"]: r for r in read_csv("link_study/observation/standardized.csv")
           if r["category"] == "Equal_category_mean" and r["min_slots_each_group"] == "1"}
    groups = {r["group"]: r for r in read_csv("link_study/intervention/group_summary.csv")
              if r["scope"] == "All"}
    contrast, = [r for r in read_csv("link_study/intervention/group_contrast.csv") if r["scope"] == "All"]
    turns = {r["group"]: r for r in read_csv("link_study/intervention/transitions.csv") if r["scope"] == "All"}
    if set(groups) != {"1-5", "6+"} or groups.keys() != turns.keys():
        raise ValueError("두 상품군의 회수율 및 방문 집계가 필요합니다.")
    for group, row in groups.items():
        traced = turns[group]
        if (int(row["sample_slots"]) != int(traced["slots"])
                or int(row["control_only"]) != int(traced["control_only_hits"])
                or not isclose(100*(float(row["control_recovery"]) - float(row["treatment_recovery"])),
                               float(row["control_minus_treatment_pp"]), abs_tol=1e-9)):
            raise ValueError(f"차단 전후 짝비교 집계가 다릅니다: {group}")
    rare, other = (float(groups[g]["control_minus_treatment_pp"]) for g in ("1-5", "6+"))
    if not isclose(rare - other, float(contrast["rare_minus_common_loss_pp"]), abs_tol=1e-9):
        raise ValueError("두 상품군의 차단 효과 차이가 개별 집계와 다릅니다.")
    return dict(obs_before_pp=float(obs["rank_only_on_link_support"]["gap_pp"]),
                obs_after_pp=float(obs["rank_and_links"]["gap_pp"]),
                rare_loss_pp=rare, nonrare_loss_pp=other,
                contrast_pp=float(contrast["rare_minus_common_loss_pp"]),
                contrast_low_pp=float(contrast["ci_low_pp"]), contrast_high_pp=float(contrast["ci_high_pp"]),
                lost=sum(int(r["control_only_hits"]) for r in turns.values()),
                unvisited_losses=sum(int(r["control_only_hits_not_visited_after_target_mask"]) for r in turns.values()),
                sampled_slots=sum(int(r["sample_slots"]) for r in groups.values()))
