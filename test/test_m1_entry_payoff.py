import unittest

import numpy as np

from strategies.m1_entry_payoff import (MODELS, components, features, first_touch, forecast,
                                         separation, structure, summarize, upper_fifth)
from strategies.m1_market import Day, QuoteBlock, prefix


def sample(year, cash, feature):
    return dict(bar=f"{year}-01-02", cash=cash, labels=components(cash, 100), risk=100,
                features={k: feature for k in MODELS["full"]})


class EntryPayoffTests(unittest.TestCase):
    def test_parts_recover_signed_and_absolute_return(self):
        for cash in (-300, 0, 50, 100, 375):
            parts = components(cash, 100)
            self.assertEqual(parts["capped"]+parts["excess"]-parts["loss"], cash/100)
            self.assertEqual(parts["absolute"], abs(cash/100))
            self.assertLessEqual(parts["capped"], 1)

    def test_only_confirmed_pivots_since_the_last_hole(self):
        prices = np.array([100, 112, 102, 117, 107])
        times = np.arange(len(prices))
        self.assertEqual(structure(prices, times, 10, 1), dict(pivots=1, high=1, low=1))
        self.assertEqual(structure(prices, times, 10, -1), dict(pivots=1, high=-1, low=-1))
        self.assertFalse(structure(prices[:-1], times[:-1], 10, 1)["pivots"])
        times[-2:] += 1
        self.assertFalse(structure(prices, times, 10, 1)["pivots"])

    def test_only_completed_buckets_and_no_entry_bar(self):
        price = np.array([100000, 100100, 100050, 90000, 110000])
        q = QuoteBlock(list("abcde"), price, price, price, price, np.full(5, 20))
        day = Day("2025-01-02", q, np.arange(478, 483), 4, "e")
        past = {60: [100000]*20, 240: [100000]*20}
        prior = [1500]*21
        actual = features(day, 3, 1, past, prior)
        self.assertEqual(actual, features(prefix(day, 3), 3, 1, past, prior))
        price[3:] = 200000
        self.assertEqual(actual, features(day, 3, 1, past, prior))
        self.assertEqual((actual["h1"], actual["h4"]), (1, 1))

    def test_fit_never_uses_current_year_outcomes(self):
        rows = [sample(2018, -100, 0), sample(2019, 300, 1), sample(2020, 10, 1),
                sample(2020, -200, 0), sample(2021, 100, 0)]
        fits = forecast(rows)
        first, later = rows[2]["predictions"], rows[-1]["predictions"]
        self.assertEqual(fits[2020]["n"], 2)
        self.assertEqual(first["net"]["mean"], 1.)
        self.assertEqual(first["absolute"]["mean"], 2.)
        rows[3]["labels"] = components(800, 100)
        forecast(rows)
        self.assertEqual(first, rows[2]["predictions"])
        self.assertNotEqual(later, rows[-1]["predictions"])

    def test_ranks_include_ties_and_never_compare_across_years(self):
        np.testing.assert_allclose(upper_fifth([3, 3, 2, 1, 1]), [.5, .5, 0, 0, 0])
        pairs = []
        for year, cash, score in ((2020, 101, 2), (2020, -101, 1), (2020, -100, 9),
                                  (2021, 101, 6), (2021, -101, 6)):
            row = sample(year, cash, 0)
            row["predictions"] = {"net": {"model": score}}
            pairs.append(row)
        result = separation(pairs, "model")
        self.assertEqual(result["auc"], .75)
        self.assertEqual(result["interval"], [.75, .75])
        self.assertIsNone(separation(pairs[:1], "model")["auc"])

    def test_missing_regular_entries_are_not_zero_return_days(self):
        rows = [dict(cash=300, risk=100, actual=None, micro=True, touch={"leg": 1}),
                dict(cash=-200, risk=100, actual=200, micro=False, touch=None)]
        result = summarize(rows)
        self.assertEqual((result["days"], result["traded"]), (2, 1))
        self.assertEqual((result["over"], result["actual_over"], result["both_over"]), (1, 1, 0))

    def test_retry_must_recover_prior_loss_before_touch(self):
        first = (1, 1, 1000, 930, 2, 930, None, np.array([1999]))
        second = (3, 1, 1000, 930, 5, 1280, None, np.array([2000, 4000]))
        self.assertIsNone(first_touch("abcdef", (first,), 2000))
        self.assertEqual(first_touch("abcdef", (first, second), 2000), dict(leg=2, bar="e"))
