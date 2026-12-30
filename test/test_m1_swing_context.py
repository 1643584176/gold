import unittest
from collections import deque

import numpy as np

from strategies.m1_directional import changes
from strategies.m1_swing_context import completed, geometry, level_band, scores


class SwingContextTest(unittest.TestCase):
    def test_complete_on_boundary_and_ignore_future_close(self):
        t = np.arange(500)
        price = 1000+t
        for width in (60, 240):
            totals, _ = completed(t, price, width, [500]*20)
            self.assertEqual(totals[width-2], 10000)
            self.assertEqual(totals[width-1], 19*500+price[width-1])
            for k in (1, width-1, width, width+1, 2*width):
                prefix, _ = completed(t[:k], price[:k], width, [500]*20)
                np.testing.assert_array_equal(prefix, totals[:k])

    def test_partial_bucket_and_empty_bucket(self):
        totals, carry = completed(np.array([25, 32, 130, 179]), np.array([1, 2, 3, 4]),
                                  60, [100]*19)
        self.assertEqual(totals.tolist(), [0, 0, 1902, 1806])
        self.assertEqual(carry, [100]*18+[2, 4])

    def test_three_confirmed_pivots_and_gap(self):
        price = np.array([1000, 1100, 2000, 1900, 1382, 1482, 2000])
        t = np.arange(len(price))
        pivots = deque(maxlen=3)
        for pivot, signal, side in changes(price, 100):
            pivots.append(pivot)
            self.assertEqual(list(changes(price[:signal+1], 100))[-1], (pivot, signal, side))
        fields = geometry(price, t, pivots, 5)
        self.assertEqual(fields["bands"], ["rest", "rest", "center"])
        self.assertEqual(fields, geometry(-price[:6], t[:6], pivots, 5))
        t[3:] += 1
        self.assertIsNone(geometry(price, t, pivots, 5))

    def test_adjacent_bands_never_share_edges(self):
        for value, expected in ((321, "rest"), (322, "lower"), (362, "center"),
                                (402, "upper"), (442, "rest"), (1000, None)):
            self.assertEqual(level_band(value, 1000, 382), expected)
        self.assertIsNone(level_band(0, 0, 382))

    def test_year_ahead_does_not_use_labels_in_same_year(self):
        def sample(date, hit):
            return dict(date=date, alignment=[1, 1], side=1, pattern=None, large=hit)
        rows = [sample("2019-01-02", True), sample("2020-01-03", False),
                sample("2020-02-04", None), sample("2020-02-05", False)]
        self.assertEqual(scores(rows)["ma"]["2020"], dict(n=2, brier=[1.0]*4))
