"""Recount both notebook metrics from saved per-user lists and write the RQ1 report."""

import numpy as np
from evaluate import K, fingerprint
from prepare import CATEGORIES, N_VALID, ROOT, SEEDS, WORK, save_json
from summarize import METRICS, recount, summarize_profile, write_csv
from tutorial import MATCH_EF, RESULTS, RUN, SEARCH_EF, load_cohort, read_json


def read_lists(file):
    with np.load(file) as data:
        return {key: data[key] for key in data}


def search_recall(approximate, exact, catalog):
    for ids in (approximate, exact):
        if (
            ids.shape != (len(exact), K)
            or np.any((ids < 0) | (ids >= catalog))
            or (np.diff(np.sort(ids, axis=1), axis=1) == 0).any()
        ):
            raise ValueError("Invalid unfiltered top ten")
    matches = (approximate[:, :, None] == exact[:, None, :]).any(axis=2)
    return matches.sum(axis=1) / K


def matched_result(case, idx, exact, baseline_validation, targets, seen):
    saved = read_lists(case / "matched.npz")
    if saved["index_sha256"].item() != idx["index_sha256"]:
        raise ValueError("Validation selection belongs to another index")
    selected = int(saved["selected_ef"])
    chosen = 0
    attempts = []
    for ef in MATCH_EF:
        if ef in SEARCH_EF:
            hits = baseline_validation[ef]
        else:
            overlap = search_recall(
                saved[f"validation_{ef}"], exact["raw"][:N_VALID], idx["catalog"]
            )
            hits = round(overlap.sum() * K)
        attempts.append((ef, hits))
        if hits * 100 >= 95 * N_VALID * K:
            chosen = ef
            break
    if chosen != selected:
        raise ValueError(
            "Selected efSearch differs from the first passing validation trial"
        )
    setting = {
        "category": idx["category"],
        "seed": idx["seed"],
        "m": idx["M"],
        "selected_ef": chosen or None,
        "validation_ann_recall": attempts[-1][1] / (N_VALID * K) if chosen else None,
        "test_ann_recall": None,
        "test_exact_hits": None,
        "test_hnsw_hits": None,
        "test_exact_ndcg": None,
        "test_hnsw_ndcg": None,
        "validation_overlap_items_by_ef": " ".join(
            f"{ef}={hits}" for ef, hits in attempts
        ),
    }
    if not chosen:
        return setting, None
    test = slice(N_VALID, None)
    profile = recount(
        saved["quality"],
        exact["quality"][test],
        targets[test],
        seen[test],
        idx["catalog"],
    )
    profile["ann_recall"] = search_recall(
        saved["raw"], exact["raw"][test], idx["catalog"]
    )
    setting.update(
        test_ann_recall=float(profile["ann_recall"].mean()),
        test_exact_hits=int(profile["exact_recall"].sum()),
        test_hnsw_hits=int(profile["ann_relevance_recall"].sum()),
        test_exact_ndcg=float(profile["exact_ndcg"].mean()),
        test_hnsw_ndcg=float(profile["ann_ndcg"].mean()),
    )
    return setting, profile


def summarize():
    RESULTS.mkdir(parents=True, exist_ok=True)
    rows, summaries, choices, audits, popular = [], [], [], [], {}
    for cat in CATEGORIES:
        split = read_json(WORK / cat / "split.json")
        expected_split = fingerprint(WORK / cat / "split.json")
        expected_queries = fingerprint(WORK / cat / "queries.npz")
        _, seen, targets = load_cohort(cat)
        pop = read_lists(RUN / cat / "popularity.npz")["quality"]
        pop_metrics = recount(
            pop[N_VALID:],
            pop[N_VALID:],
            targets[N_VALID:],
            seen[N_VALID:],
            split["train_items"],
        )
        popular[cat] = {
            k: float(pop_metrics[k].mean()) for k in ("exact_recall", "exact_ndcg")
        }
        test_profiles = {ef: [] for ef in SEARCH_EF}
        matched, settings = [], []
        for seed in SEEDS:
            case = RUN / cat / str(seed)
            idx = read_json(case / "build.json")
            checks = read_json(case / "exact_checks.json")
            if (
                idx["category"],
                idx["seed"],
                idx["catalog"],
                idx["M"],
                idx["faiss_threads"],
                idx["faiss"],
                idx["split_sha256"],
                idx["queries_sha256"],
            ) != (
                cat,
                seed,
                split["train_items"],
                32,
                1,
                "1.15.1",
                expected_split,
                expected_queries,
            ):
                raise ValueError("Index and evaluation protocol mismatch")
            audits.append(dict(**idx, **checks))
            exact = read_lists(case / "exact.npz")
            if exact["raw"].shape != (len(targets), K):
                raise ValueError("Incomplete unfiltered Exact rankings")
            for stage in (slice(None, N_VALID), slice(N_VALID, None)):
                recount(
                    exact["quality"][stage],
                    exact["quality"][stage],
                    targets[stage],
                    seen[stage],
                    idx["catalog"],
                )
            validation_overlap = {}
            for ef in SEARCH_EF:
                ann = read_lists(case / f"ef{ef}.npz")
                raw = search_recall(ann["raw"], exact["raw"], idx["catalog"])
                for label, sl in (
                    ("validation", slice(None, N_VALID)),
                    ("test", slice(N_VALID, None)),
                ):
                    prof = recount(
                        ann["quality"][sl],
                        exact["quality"][sl],
                        targets[sl],
                        seen[sl],
                        idx["catalog"],
                    )
                    prof["ann_recall"] = raw[sl]
                    row = {
                        "category": cat,
                        "seed": seed,
                        "split": label,
                        "m": 32,
                        "ef": ef,
                        "users": len(raw[sl]),
                        "overlap_items": round(raw[sl].sum() * K),
                        "exact_hits": int(prof["exact_recall"].sum()),
                        "hnsw_hits": int(prof["ann_relevance_recall"].sum()),
                    }
                    row.update({k: float(prof[k].mean()) for k in METRICS})
                    rows.append(row)
                    if label == "validation":
                        validation_overlap[ef] = row["overlap_items"]
                    else:
                        test_profiles[ef].append(prof)
            setting, profile = matched_result(
                case, idx, exact, validation_overlap, targets, seen
            )
            settings.append(setting["selected_ef"])
            choices.append(setting)
            if profile is not None:
                matched.append(profile)
        warm = targets[N_VALID:] >= 0
        for ef in SEARCH_EF:
            summaries.append(
                summarize_profile(
                    cat, f"ef{ef}", test_profiles[ef], warm, [ef] * len(SEEDS)
                )
            )
        summaries.append(summarize_profile(cat, "matched_95", matched, warm, settings))
    write_csv(RESULTS / "metrics.csv", rows)
    write_csv(RESULTS / "category_summary.csv", summaries)
    write_csv(RESULTS / "selected_settings.csv", choices)
    write_csv(
        RESULTS / "popularity.csv",
        [
            {"category": c, "recall": p["exact_recall"], "ndcg": p["exact_ndcg"]}
            for c, p in popular.items()
        ],
    )
    save_json(
        RESULTS / "verification.json",
        {
            "models": audits,
            "seed_count": len(SEEDS),
            "numpy": np.__version__,
            "adam_reference": read_json(
                ROOT / "rq1/optimizer/results/optimizer_verification.json"
            ),
            "measured_rows": len(rows),
            "data_protocol": "RQ1 frozen split, h=5; validation 2000, test 8000; cold targets included",
            "learning": "BPR Adam, lr=0.01, batch=1024, L2=0.05, dimension=64, epochs=50",
            "raw_search": "IndexFlatIP and IndexHNSWFlat return 10 with no exclusions",
            "quality_search": "K + maximum training history length in category; remove seen items and keep the first ten",
        },
    )
    report(summaries, choices, popular)
    print(
        f"Verified {len(audits)} models and {len(rows)} split/seed/ef measurements.",
        flush=True,
    )


def report(rows, choices, popular):
    lookup = {(r["category"], r["condition"]): r for r in rows}
    out = [
        "# 튜토리얼 방식으로 측정한 RQ1 결과",
        "",
        "보고서에서 선정한 네 카테고리의 분할과 평가 사용자를 유지했다. 각 카테고리에서 학습 이력이 5개인 사용자 중 검증 2,000명과 테스트 8,000명을 고정하고, 시드 42·43·44에서 측정한 값을 평균했다. 학습 카탈로그 밖에 있는 마지막 리뷰 상품은 추천 평가에서 0점이다.",
        "",
    ]
    out += [
        "",
        "## 실제 마지막 리뷰 상품에 대한 추천 품질",
        "",
        "튜토리얼 5-3절처럼 각 카테고리의 전체 사용자 중 가장 긴 학습 이력만큼 추가 후보를 검색했다. 검증 단계에서는 학습 상품을, 테스트 단계에서는 학습 상품과 직전 검증 상품을 제외하고 10개를 골랐다. HR@10은 사용자마다 마지막 리뷰 상품 하나를 평가하므로 추천 Recall@10과 같다. NDCG@10은 맞힌 상품이 앞쪽에 있을수록 크다.",
        "",
        "| 카테고리 | 인기순 HR@10 | Exact HR@10 | HNSW HR@10 (ef=10) | HNSW HR@10 (ef=160) | Exact NDCG@10 | HNSW NDCG@10 (ef=10) | HNSW NDCG@10 (ef=160) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for cat in (*CATEGORIES, "평균"):
        values = []
        for c in CATEGORIES if cat == "평균" else [cat]:
            low, high = lookup[c, "ef10"], lookup[c, "ef160"]
            values.append(
                [
                    popular[c]["exact_recall"],
                    low["exact_recall"],
                    low["ann_relevance_recall"],
                    high["ann_relevance_recall"],
                    low["exact_ndcg"],
                    low["ann_ndcg"],
                    high["ann_ndcg"],
                ]
            )
        v = np.mean(values, axis=0)
        out.append(
            "| "
            + cat
            + " | "
            + " | ".join([*(f"{n:.5%}" for n in v[:4]), *(f"{n:.6f}" for n in v[4:])])
            + " |"
        )
    high = [lookup[c, "ef160"] for c in CATEGORIES]
    total = sum(r["seeds"] * r["test_users_per_seed"] for r in high)
    exact_hits = sum(
        round(r["exact_recall"] * r["seeds"] * r["test_users_per_seed"]) for r in high
    )
    ann_hits = sum(
        round(r["ann_relevance_recall"] * r["seeds"] * r["test_users_per_seed"])
        for r in high
    )
    pop_rate = np.mean([popular[c]["exact_recall"] for c in CATEGORIES])
    pop_ndcg = np.mean([popular[c]["exact_ndcg"] for c in CATEGORIES])
    out.extend(
        [
            "",
            f"네 카테고리 평균에서 인기순의 추천 Recall@10은 {pop_rate:.5%}, NDCG@10은 {pop_ndcg:.6f}였다. 같은 사용자를 세 학습 시드로 평가한 {total:,}건에서 Exact는 {exact_hits}건, HNSW(ef=160)는 {ann_hits}건을 맞혔다.",
        ]
    )
    out += [
        "",
        "### 같은 사용자의 추천 품질 차이",
        "",
        "efSearch=160에서 HNSW와 Exact의 차이를 계산했다. 적중 건수의 분모는 카테고리당 사용자 8,000명 × 시드 3개다. 95% 구간은 같은 사용자의 두 검색 결과와 세 시드를 함께 재표집한 부트스트랩 구간이다.",
        "",
        "| 카테고리 | Exact 적중 | HNSW 적중 | 추천 Recall 차이 (%p) [95% 구간] | NDCG 차이 [95% 구간] |",
        "|---|---:|---:|---:|---:|",
    ]
    for r in high:
        n = r["test_users_per_seed"] * r["seeds"]
        out.append(
            f"| {r['category']} | {round(r['exact_recall'] * n)} | {round(r['ann_relevance_recall'] * n)} | "
            f"{r['delta_recall'] * 100:+.5f} [{r['delta_recall_ci_low'] * 100:+.5f}, {r['delta_recall_ci_high'] * 100:+.5f}] | "
            f"{r['delta_ndcg']:+.6f} [{r['delta_ndcg_ci_low']:+.6f}, {r['delta_ndcg_ci_high']:+.6f}] |"
        )
    out += [
        "",
        "## 검색 결과 일치율",
        "",
        "튜토리얼 5-2절에 따라 이미 본 상품을 포함해 Exact와 HNSW가 각각 반환한 10개 상품의 교집합을 10으로 나눴다. HNSW는 M=32이며, 표의 열은 efSearch다.",
        "",
        "| 카테고리 | " + " | ".join(str(e) for e in SEARCH_EF) + " |",
        "|---|" + "---:|" * len(SEARCH_EF),
    ]
    for cat in (*CATEGORIES, "평균"):
        vals = [
            np.mean(
                [
                    lookup[c, f"ef{ef}"]["ann_recall"]
                    for c in (CATEGORIES if cat == "평균" else [cat])
                ]
            )
            for ef in SEARCH_EF
        ]
        out.append("| " + cat + " | " + " | ".join(f"{v:.2%}" for v in vals) + " |")
    out += [
        "",
        "## RQ1의 동일 정확도 비교",
        "",
        "튜토리얼 설정(10~160)에서 시작해 목표에 미달한 시드는 192·224·256·320·384·512·768·1,024·1,536·2,048 순으로 검증 탐색을 확장했다. 시드마다 검증 사용자 2,000명에서 검색 일치율 95%를 처음 넘거나 달성한 설정을 고정한 뒤, 별도의 테스트 사용자 8,000명에서 추천 품질을 쟀다.",
        "",
        "| 카테고리 | 선택한 efSearch (42 / 43 / 44) | 테스트 ANN Recall@10 | Exact 추천 Recall@10 | HNSW 추천 Recall@10 | Exact NDCG@10 | HNSW NDCG@10 |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for cat in CATEGORIES:
        row = lookup[cat, "matched_95"]
        es = " / ".join(
            str(c["selected_ef"] or "—") for c in choices if c["category"] == cat
        )
        vals = (
            "— | — | — | — | —"
            if row["ann_recall"] is None
            else f"{row['ann_recall']:.2%} | {row['exact_recall']:.5%} | {row['ann_relevance_recall']:.5%} | {row['exact_ndcg']:.6f} | {row['ann_ndcg']:.6f}"
        )
        out.append(f"| {cat} | {es} | {vals} |")
    out += [
        "",
        "## 구현 및 검증",
        "",
        "각 시드에서는 기존 최적화 비교에서 학습한 BPR-Adam 벡터를 사용했다. 학습률 0.01, 배치 크기 1,024, 50 epochs, 차원 64, L2 계수 0.05를 적용했다. C++ Adam 구현은 동일한 초기값과 학습 샘플로 PyTorch Adam과 수치 대조했다. 원본 노트북과 학습 난수열은 다르다. [수치 검증](verification.json)",
        "",
        "원본 노트북과 같은 NumPy 2.1.3과 FAISS 1.15.1을 사용했다. 사용자 벡터에 1, 상품 벡터에 학습된 상품 편향을 붙여 65차원 내적으로 검색했다. 한 스레드에서 그래프를 구축하고 사용자별로 하나씩 검색했다. 평가 결과를 저장한 뒤 상품 ID 범위와 중복, 이미 본 상품 제외, 정답 순위 및 목록 교집합을 검산했다.",
        "",
        "시드별 원자료에는 적중 사용자 수가, 카테고리 요약에는 고정 efSearch별 품질 차이와 95% 부트스트랩 구간이 있다. [시드별 측정](metrics.csv) · [카테고리 요약](category_summary.csv) · [인기순 기준선](popularity.csv) · [검증 설정 선택](selected_settings.csv) · [모델 및 인덱스 검증](verification.json)",
    ]
    parity = RESULTS / "notebook_parity.json"
    if parity.is_file():
        evidence = read_json(parity)
        models = evidence["models"]
        if {(row["category"], row["seed"]) for row in models} != {
            (c, s) for c in CATEGORIES for s in SEEDS
        }:
            raise ValueError("Incomplete notebook replay")
        queries_checked = sum(row["test_users"] for row in models)
        out.extend(
            [
                "",
                f"제공된 노트북의 검색·추천·평가 함수를 직접 실행했다. 모델 12개에서 테스트 쿼리 {queries_checked:,}건을 골라 Exact와 HNSW 다섯 설정의 원본·필터링된 상품 목록과 추천 지표를 대조했다. [노트북 대조 기록](notebook_parity.json)",
            ]
        )
    path = RESULTS / "report_ko.md"
    temp = path.with_suffix(".tmp")
    temp.write_text("\n".join(out) + "\n")
    temp.replace(path)


if __name__ == "__main__":
    summarize()
