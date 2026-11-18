import contextlib
import csv
import gzip
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import future
import numpy as np
from evaluate import fingerprint
from future_summary import score


class FutureMetricsTest(unittest.TestCase):
    def test_all_future_products_including_cold_and_rank_independence(self):
        truth = [set(range(20)), {0, -1}]
        top = np.array(
            [[0, 1, 2, 3, 4, 5, 6, 21, 22, 23], [24, 0, 25, 26, 27, 28, 29, 30, 31, 32]]
        )
        seen = np.full((2, 1), 39)
        for recs in (top, top[:, ::-1]):
            np.testing.assert_allclose(
                score(recs, seen, truth, 40), [[0.7, 0.35], [0.1, 0.5]]
            )

    def test_exact_filters_all_past_products_even_beyond_initial_candidates(self):
        items = np.arange(55, dtype=np.float32)[:, None]
        queries = np.ones((2, 1), dtype=np.float32)
        seen = [np.arange(25, 55), np.array([54])]
        recs = future.exact_lists(items, queries, seen, 40)
        np.testing.assert_equal(recs[0], np.arange(24, 14, -1))
        np.testing.assert_equal(recs[1], np.arange(53, 43, -1))
        scores = score(recs, seen, [{23, 24}, {53, -1}], 55)
        np.testing.assert_allclose(scores, [[0.2, 1.0], [0.1, 0.5]])

    def test_every_user_trains_on_the_whole_prefix(self):
        sizes = [3, 6, 8, 20, 60]
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            raw = root / "raw" / "test.csv.gz"
            raw.parent.mkdir()
            with gzip.open(raw, "wt") as f:
                rows = csv.writer(f)
                rows.writerow(["user_id", "parent_asin", "timestamp"])
                for user, n in enumerate(sizes):
                    for seq in reversed(range(n)):
                        rows.writerow([user, f"p{seq:03d}", 10 + seq])
                    rows.writerow([user, "p000", 100])
            (root / "manifest.json").write_text(
                json.dumps(
                    {"categories": {"test": {"source": {"sha256": fingerprint(raw)}}}}
                )
            )
            census = root / "categories/test/summary.json"
            census.parent.mkdir(parents=True)
            census.write_text(
                json.dumps(
                    {
                        "retained_users": len(sizes),
                        "train_interactions": sum(n - 2 for n in sizes),
                    }
                )
            )
            with (
                patch.multiple(
                    future,
                    ROOT=root,
                    WORK=root / "run",
                    HISTORY_POLICY="all",
                    N_VALID=1,
                    N_TEST=4,
                ),
                contextlib.redirect_stdout(io.StringIO()),
            ):
                future.prepare("test")
                audit, users, past, offsets, targets = future.load_split("test")
            self.assertEqual(audit["train_items"], 48)
            for u, hist, held in zip(
                users, past, np.split(targets, offsets[1:-1]), strict=True
            ):
                n = sizes[u]
                h = [1, 4, 6, 16, 48][u]
                np.testing.assert_array_equal(hist, range(h))
                np.testing.assert_array_equal(
                    held, [i if i < 48 else -(i - 47) for i in range(h, n)]
                )

    def test_ten_correct_out_of_twenty_future_products(self):
        scores = score(np.arange(10)[None, :], np.array([[39]]), [set(range(20))], 40)
        np.testing.assert_allclose(scores, [[1.0, 0.5]])


if __name__ == "__main__":
    unittest.main()
