"""한국어 보고서가 사용하는 카테고리 순서와 집계 CSV."""
import csv
from math import isclose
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
