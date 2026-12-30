import unittest
from datetime import datetime, timedelta

import numpy as np

from strategies.m1_market import session
from strategies.m1_swing_streak import observe, outcome, paired, predict, signals


def sample(prices, gap=None):
    start = datetime.fromisoformat("2026-12-22T06:00:00+00:00")
    rows = []
    for n, price in enumerate(prices):
        t = start+timedelta(minutes=n+int(gap is not None and n >= gap))
        op = prices[max(n-1, 0)]
        rows.append([t.isoformat(), op, max(op, price), min(op, price), price, 1, 20])
    return session(rows)


def rows_for(day):
    avg = [np.full(len(day.times), 200000), np.zeros(len(day.times))]
    return list(observe(day, avg, dict(band="normal", previous=100, previous_ref=100), 100))


class SwingStreakTest(unittest.TestCase):
    def test_reset_after_exact_one_unit_and_closed_prefixes(self):
        prices = np.array([100, 110, 113, 103, 101, 111, 121, 111, 101])
        op = np.r_[100, prices[:-1]]
        t = np.arange(len(prices))
        seq = list(signals(op, prices, t, 10))
        self.assertEqual([e["group"] for e in seq], ["first", "one", "many", "zero"])
        for r in seq:
            k = r["signal"]+1
            self.assertEqual(list(signals(op[:k], prices[:k], t[:k], 10))[-1], r)

    def test_repeated_immediate_flips_have_no_prior_extension(self):
        rows = rows_for(sample([100, 101, 100, 101, 100]))
        self.assertEqual([r["streak"] for r in rows], [None, 1, 2, 3])
        self.assertEqual(rows[-1]["end"], "cutoff")
        self.assertIsNone(rows[-1]["large"])

    def test_no_count_across_missing_quote(self):
        rows = rows_for(sample([100, 101, 100, 101, 120, 121, 122], gap=4))
        self.assertEqual([r["group"] for r in rows], ["first", "one", "many", "first"])
        self.assertEqual(rows[-2]["end"], "gap")
        self.assertIsNone(rows[-2]["adverse"])
        self.assertEqual(rows[-1]["end"], "cutoff")

    def test_next_open_and_mirror_sides(self):
        for side in (-1, 1):
            close = 1000+side*np.array([0, 10, 21, 51, 55, 45])
            op = 1000+side*np.array([0, 0, 15, 21, 51, 55])
            info = outcome(op, close, close+2, close-2, 1, side, 10, "gap")
            self.assertEqual((info["end"], info["elapsed"]), ("target", 3))
            close[3] = 1000+11*side
            info = outcome(op, close, close+2, close-2, 1, side, 10, "cutoff")
            self.assertEqual((info["end"], info["elapsed"]), ("reversal", 2))
            self.assertEqual(info["adverse"], 6)

    def test_no_current_year_labels_in_fits(self):
        rows = rows_for(sample([100, 101, 105, 104, 105, 104]))
        training = [dict(r, bar=r["bar"].replace("2026", "2019")) for r in rows]
        self.assertTrue(predict(training+rows))
        original = [r["p"].copy() for r in rows]
        for r in rows:
            r["large"] = False
        self.assertTrue(predict(training+rows))
        self.assertEqual(original, [r["p"] for r in rows])
        self.assertNotIn("many_minus_zero_pp", paired(rows[:1]))
