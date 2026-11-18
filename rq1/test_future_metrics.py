import unittest

import numpy as np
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

    def test_ten_correct_out_of_twenty_future_products(self):
        scores = score(np.arange(10)[None, :], np.array([[39]]), [set(range(20))], 40)
        np.testing.assert_allclose(scores, [[1.0, 0.5]])


if __name__ == "__main__":
    unittest.main()
