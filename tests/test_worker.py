"""Independent exact oracle checks for the production disk-backed census worker.

Run with ``python -m unittest discover -s tests -v`` from the project root.
The fixtures include all source rows; no production data are used here.
"""
from __future__ import annotations

import csv
import json
from pathlib import Path
import random
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tests"))

from reference import reference
from worker import process_category


def csv_rows(path):
    with Path(path).open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


class WorkerOracleTests(unittest.TestCase):
    maxDiff = None

    def run_rows(self, rows, category="Synthetic"):
        temporary = tempfile.TemporaryDirectory(prefix="amazon-census-test-")
        self.addCleanup(temporary.cleanup)
        root = Path(temporary.name)
        source = root / "source.csv"
        with source.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.writer(handle)
            writer.writerow(["user_id", "parent_asin", "rating", "timestamp"])
            for user, item, timestamp in rows:
                # Deliberately varied ratings must never change inclusion.
                writer.writerow([user, item, "ignored", timestamp])
        out = root / "out"
        actual = process_category(source, out, category, memory_limit="512MB", threads=2,
                                  temp_dir=root / "spill")
        expected = reference(rows, category)
        self.assert_outputs(actual, out, expected)
        return actual, out, expected

    def assert_outputs(self, actual, out, expected):
        self.assertIsInstance(actual, dict)
        on_disk = json.loads((out / "summary.json").read_text())
        for key, value in expected["summary"].items():
            with self.subTest(summary_field=key):
                self.assertIn(key, actual)
                if isinstance(value, float):
                    self.assertAlmostEqual(actual[key], value, places=11)
                    self.assertAlmostEqual(on_disk[key], value, places=11)
                else:
                    self.assertEqual(actual[key], value)
                    self.assertEqual(on_disk[key], value)

        history = csv_rows(out / "user_history_histogram.csv")
        degree = csv_rows(out / "item_degree_histogram.csv")
        self.assertEqual({int(row["train_history_length"]): int(row["user_count"])
                          for row in history}, expected["history_histogram"])
        self.assertEqual({int(row["degree"]): int(row["item_count"])
                          for row in degree}, expected["degree_histogram"])
        self.assertEqual(len(history), len(expected["history_histogram"]))
        self.assertEqual(len(degree), len(expected["degree_histogram"]))
        self.assertEqual(sum(int(row["item_count"]) for row in degree), actual["train_items"])
        self.assertEqual(sum(int(row["degree"]) * int(row["item_count"]) for row in degree),
                         actual["train_interactions"])
        self.assertEqual(sum(int(row["user_count"]) for row in history), actual["retained_users"])
        self.assertEqual(sum(int(row["train_history_length"]) * int(row["user_count"])
                             for row in history), actual["train_interactions"])

        capacity = csv_rows(out / "evaluation_capacity.csv")
        self.assertEqual(len(capacity), len(expected["capacities"]))
        self.assertEqual([int(row["train_history_length"]) for row in capacity],
                         sorted(expected["capacities"]))
        for row in [*history, *degree, *capacity]:
            self.assertEqual(row["category"], actual["category"])
        for row in capacity:
            h = int(row["train_history_length"])
            users = expected["capacities"][h]
            fields = {
                "user_count": len(users),
                "validation_warm_users": sum(u["val_warm"] for u in users),
                "test_warm_users": sum(u["test_warm"] for u in users),
                "both_warm_users": sum(u["val_warm"] and u["test_warm"] for u in users),
                "validation_candidates_ge10_users": sum(u["val_candidates"] >= 10 for u in users),
                "test_candidates_ge10_users": sum(u["test_candidates"] >= 10 for u in users),
                "validation_warm_candidates_ge10_users": sum(u["val_warm"] and u["val_candidates"] >= 10 for u in users),
                "test_warm_candidates_ge10_users": sum(u["test_warm"] and u["test_candidates"] >= 10 for u in users),
            }
            for prefix, source in [("validation", "val_candidates"), ("test", "test_candidates")]:
                values = [u[source] for u in users]
                fields.update({f"{prefix}_candidates_min": min(values),
                               f"{prefix}_candidates_max": max(values),
                               f"{prefix}_candidates_sum": sum(values)})
                self.assertAlmostEqual(float(row[f"{prefix}_candidates_mean"]),
                                       sum(values)/len(values), places=10)
            for key, value in fields.items():
                with self.subTest(history=h, capacity_field=key):
                    self.assertEqual(int(row[key]), value)
            self.assertFalse(any("pass" in k.lower() or "eligible_category" in k.lower()
                                 for k in row), "Capacity files must not classify categories.")
        self.assertTrue((out / "validation.json").is_file())
        self.assertTrue((out / "invalid_rows.json").is_file())

    def test_dedup_minimum_timestamp_ties_split_and_cold_targets(self):
        rows = [
            ("u1", "b", 99), ("u1", "d", 40), ("u1", "b", 20),
            ("u1", "a", 20), ("u1", "c", 30), ("u1", "b", 25),
            ("u2", "b", 40), ("u2", "a", 30), ("u2", "c", 10),
            ("single", "x", 1), ("single", "x", 2),
            ("double", "y", 2), ("double", "x", 1),
        ]
        actual, _, expected = self.run_rows(rows)
        self.assertEqual(expected["train"]["u1"], ["a", "b"])
        self.assertEqual(expected["valid"]["u1"], "c")
        self.assertEqual(expected["test"]["u1"], "d")
        self.assertEqual(actual["validation_cold_targets"], 0)
        self.assertEqual(actual["test_cold_targets"], 1)
        self.assertEqual(actual["duplicate_records_removed"], 3)

    def test_even_item_count_median_is_middle_pair_average(self):
        rows = [("u1", "A", 1), ("u1", "C", 2), ("u1", "D", 3),
                ("u2", "A", 1), ("u2", "E", 2), ("u2", "F", 3),
                ("u3", "B", 1), ("u3", "G", 2), ("u3", "H", 3)]
        actual, _, _ = self.run_rows(rows)
        self.assertEqual(actual["item_degree_median"], 1.5)
        self.assertEqual(actual["item_degree_mean"], 1.5)
        self.assertEqual(actual["item_degree_one_ratio"], 0.5)

    def test_candidates_below_and_above_ten_without_category_exclusion(self):
        rows = []
        for i in range(16):
            rows.extend([(f"u{i}", f"i{i:03}", 1),
                         (f"u{i}", f"i{(i+1)%16:03}", 2),
                         (f"u{i}", f"cold{i}", 3)])
        rows.extend(("long", f"i{i:03}", i) for i in range(14))
        actual, out, _ = self.run_rows(rows)
        capacity = {int(r["train_history_length"]): r for r in csv_rows(out / "evaluation_capacity.csv")}
        self.assertEqual(actual["retained_users"], 17)
        self.assertEqual(int(capacity[1]["validation_candidates_ge10_users"]), 16)
        self.assertEqual(int(capacity[12]["test_candidates_ge10_users"]), 0)
        self.assertEqual(int(capacity[12]["validation_candidates_min"]), 4)
        self.assertEqual(int(capacity[12]["test_candidates_min"]), 3)

    def test_long_history_and_non_ascii_item_order_not_truncated(self):
        rows = [("long", f"item{i:03}", 100-i) for i in range(54)]
        rows += [("unicode", "가", 1), ("unicode", "Z", 1),
                 ("unicode", "a", 1), ("unicode", "ä", 1)]
        actual, _, expected = self.run_rows(rows)
        self.assertEqual(actual["max_train_history"], 52)
        self.assertEqual(expected["train"]["unicode"], ["Z", "a"])

    def test_all_users_excluded(self):
        self.run_rows([("u1", "a", 1), ("u2", "a", 1), ("u2", "b", 2),
                       ("u1", "a", 8)])

    def test_header_only_empty_data(self):
        self.run_rows([])

    def test_randomized_full_results_against_independent_oracle(self):
        for seed in range(8):
            rng = random.Random(seed)
            rows = []
            for user in range(25):
                for j in range(rng.randrange(1, 14)):
                    item = f"i{rng.randrange(30):02}"
                    timestamp = rng.randrange(6)  # Many ties and repeat pairs.
                    rows.append((f"u{user:02}", item, timestamp))
                    if rng.random() < 0.15:
                        rows.append((f"u{user:02}", item, timestamp + rng.randrange(1, 8)))
            rng.shuffle(rows)
            with self.subTest(seed=seed):
                self.run_rows(rows, f"Random{seed}")

    def assert_invalid(self, content, required_diagnostic=True):
        with tempfile.TemporaryDirectory(prefix="amazon-census-invalid-") as temporary:
            root = Path(temporary)
            source = root / "source.csv"
            source.write_text(content)
            out = root / "out"
            with self.assertRaises((ValueError, RuntimeError)):
                process_category(source, out, "Invalid", memory_limit="512MB", threads=2,
                                 temp_dir=root / "spill")
            if required_diagnostic:
                self.assertTrue((out / "invalid_rows.json").is_file())
                diagnostic = json.loads((out / "invalid_rows.json").read_text())
                self.assertTrue(diagnostic, "Bad rows must leave a nonempty diagnostic.")

    def test_missing_required_column_fails(self):
        self.assert_invalid("user_id,parent_asin,rating\nu,a,5\n", required_diagnostic=False)

    def test_invalid_required_values_fail_with_diagnostics(self):
        for row in [",a,5,1", "u,,5,1", "u,a,5,", "u,a,5,1.5",
                    "u,a,5,banana", "  ,a,5,1", "u,   ,5,1"]:
            with self.subTest(row=row):
                self.assert_invalid("user_id,parent_asin,rating,timestamp\n" + row + "\n")

    def test_malformed_csv_fails_with_diagnostics(self):
        self.assert_invalid("user_id,parent_asin,rating,timestamp\nu,a,5,1,extra\n")


if __name__ == "__main__":
    unittest.main()
