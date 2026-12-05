"""재학습 없이 원 분할에서 인기순 추천과 Arts–Patio 차이를 계산한다."""
import argparse
import csv
import json
import os
import sys
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np


CATEGORIES = ("Health_and_Household", "Toys_and_Games", "Patio_Lawn_and_Garden", "Arts_Crafts_and_Sewing")


def panel(users, arrays, order, positions, degrees):
    offsets, future_offsets = arrays["seen_offsets"], arrays["future_offsets"]
    user_recalls = []
    warm_recalls = []
    hits = rank_11_100 = rare_targets = rare_slots = 0
    for index in users:
        seen = arrays["seen_items"][offsets[index]:offsets[index + 1]]
        future = arrays["targets"][future_offsets[index]:future_offsets[index + 1]]
        warm = future[future >= 0]
        if len(future) == 0 or np.intersect1d(seen, warm).size:
            raise ValueError("비어 있거나 과거 상품과 겹치는 정답")
        past_positions = np.sort(positions[seen])
        pos = positions[warm]
        ranks = 1 + pos - np.searchsorted(past_positions, pos)
        top = order[:len(seen) + 10]
        top = top[~np.isin(top, seen)][:10]
        num = np.count_nonzero(ranks <= 10)
        if len(top) != 10 or np.intersect1d(warm, top).size != num:
            raise ValueError("과거 상품 제외 후 순위와 적중 수가 다릅니다")
        rare_slots += np.count_nonzero(degrees[top] <= 5)
        rare_targets += np.count_nonzero(degrees[warm] <= 5)
        rank_11_100 += np.count_nonzero((ranks > 10) & (ranks <= 100))
        hits += num
        user_recalls.append(num / len(future))
        if len(warm):
            warm_recalls.append(num / len(warm))
    return dict(users=len(user_recalls), hits=int(hits), recall=float(np.mean(user_recalls)),
                warm_recall=float(np.mean(warm_recalls)), rank_11_100=int(rank_11_100),
                rare_targets=int(rare_targets), rare_slots=int(rare_slots)), user_recalls


def calculate(work):
    outputs, histograms = [], []
    for category in CATEGORIES:
        case = work / category
        meta = json.loads((case / "split.json").read_text())
        degrees = np.bincount(np.memmap(case / "items.i32", dtype=np.int32, mode="r"),
                              minlength=meta["train_items"])
        if len(degrees) != meta["train_items"] or not degrees.all():
            raise ValueError("학습 상품이 분할 명세와 다릅니다")
        order = np.lexsort((np.arange(len(degrees)), -degrees))
        positions = np.empty_like(order)
        positions[order] = np.arange(len(order))
        with np.load(case / "cohort.npz") as source:
            arrays = {key: source[key] for key in ("seen_items", "targets", "seen_offsets", "future_offsets")}
        nval, ntest = (meta[split]["users"] for split in ("validation", "test"))
        if (nval, ntest) != (2000, 8000) or len(arrays["future_offsets"]) != nval + ntest + 1:
            raise ValueError("보고서의 검증/테스트 사용자 수와 다릅니다")
        inputs = (arrays, order, positions, degrees)
        valid, _ = panel(range(nval), *inputs)
        test, recalls = panel(range(nval, nval + ntest), *inputs)
        outputs.append(dict(category=category, rare_catalog_share=float(np.mean(degrees <= 5)),
                            validation_users=nval, validation_hits=valid["hits"],
                            validation_macro_recall=valid["recall"], test_users=ntest, test_hits=test["hits"],
                            test_macro_recall=test["recall"], test_macro_recall_available=test["warm_recall"],
                            top10_share_train_reviews=float(degrees[order[:10]].sum() / degrees.sum()),
                            test_targets_rank_11_100=test["rank_11_100"], available_rare_targets=test["rare_targets"],
                            rare_recommendation_slots=test["rare_slots"]))
        if category in CATEGORIES[-2:]:
            values, counts = np.unique(recalls, return_counts=True)
            histograms.extend(dict(category=category, user_recall=float(value), users=int(count))
                              for value, count in zip(values, counts))
    return outputs, histograms


def contrast(histograms):
    # 사용자별 적중 비율의 도수만 있어도 동일한 복원추출을 수행할 수 있다.
    stats = []
    for seed, category in enumerate(reversed(CATEGORIES[-2:]), 20261205):
        group = sorted((float(r["user_recall"]), int(r["users"])) for r in histograms if r["category"] == category)
        values, counts = (np.array(col) for col in zip(*group))
        n = counts.sum()
        if n != 8000 or np.any(counts <= 0):
            raise ValueError(f"테스트 사용자 8,000명이 필요합니다: {category}")
        rng = np.random.default_rng(seed)
        population = np.repeat(values, counts)
        draws = np.empty(30000)
        for start in range(0, len(draws), 64):
            block = draws[start:start + 64]
            indices = rng.integers(0, n, size=(len(block), n), dtype=np.int32)
            block[:] = 100 * population[indices].mean(axis=1)
        low, high = np.quantile(draws, [.0125, .9875])
        stats.append((100 * np.dot(counts, values) / n, low, high))
    arts, patio = stats
    return [dict(scope="Arts_minus_Patio", metric="popularity", unit="percentage_points",
                 estimate=arts[0]-patio[0], ci95_low=arts[1]-patio[2], ci95_high=arts[2]-patio[1],
                 ci_method="Bonferroni_difference_of_two_97.5pct_user_bootstrap_intervals",
                 test_users_per_category=8000, bootstrap_draws=30000)]


def write_csv(path, rows):
    with NamedTemporaryFile(mode="w", newline="", encoding="utf-8", dir=path.parent, delete=False) as stream:
        stage = Path(stream.name)
        try:
            w = csv.DictWriter(stream, fieldnames=rows[0])
            w.writeheader()
            w.writerows(rows)
            stream.flush()
            os.replace(stage, path)
        finally:
            stage.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--work", type=Path, help="카테고리별 원 분할 디렉터리")
    inputs.add_argument("--histogram", type=Path, help="동봉한 사용자 Recall 도수표로 구간만 다시 계산")
    parser.add_argument("--out", type=Path, help="CSV 출력 디렉터리")
    parser.add_argument("--json", action="store_true", help="파일을 쓰지 않고 집계값을 표준 출력에 표시")
    args = parser.parse_args()
    if not args.out and not args.json:
        parser.error("--out 또는 --json이 필요합니다")
    tables = {}
    if args.work:
        rows, histograms = calculate(args.work)
        tables.update(popularity=rows, popularity_histogram=histograms)
    else:
        with args.histogram.open(encoding="utf-8", newline="") as stream:
            histograms = list(csv.DictReader(stream))
    tables["popularity_contrast"] = contrast(histograms)
    if args.out:
        args.out.mkdir(parents=True, exist_ok=True)
        for key, rows in tables.items():
            write_csv(args.out / (key + ".csv"), rows)
    if args.json:
        json.dump(tables, sys.stdout, allow_nan=False)
        print()


if __name__ == "__main__":
    main()
