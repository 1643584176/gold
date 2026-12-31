import unittest

import numpy as np

from strategies.m1_market import Day, QuoteBlock, prefix
from strategies.m1_range_context import (compare, merge_ranges, moments, predict, reference_coverage,
                                         remaining, snapshot, walk_forward)


def market(closes):
    c = np.asarray(closes, dtype=np.int64)
    q = QuoteBlock([str(i) for i in range(len(c))], c.copy(), c+10, c-10, c, np.full(len(c), 20))
    return Day("2025-01-07", q, np.arange(len(c)), len(c)-1, "end")


def row(n, outcome):
    band = dict(location=n/10, tracking=n/30, expansion=.1)
    return dict(k=n, band=band, before=dict(band, location=-n/10), side=1, distance=230,
                state="partial", group="ahead", result=outcome)


class RangeContextTest(unittest.TestCase):
    def test_union_never_charges_the_same_cent_twice(self):
        self.assertEqual(merge_ranges([(12, 19), (0, 11), (7, 13), (40, 50),
                                       (45, 50), (51, 51), (50, 53)]), [(0, 19), (40, 53)])

    def test_prior_partial_fill_is_frozen_despite_later_full_cross_and_refill(self):
        for side in (1, -1):
            c = np.array([310, 245, 180, 240, 220, 320, 280, 300, 301])
            day = market(c if side == 1 else 1000-c)
            first = (0, 1, 3, -side, 130)
            during = (3, 4, 6, side, 80)
            now = (4, 5, 7, side, 60)
            snap = remaining(day, [first, during, now])[4][side]
            self.assertEqual(snap, [(240, 300)] if side == 1 else [(-760, -700)])
            self.assertEqual(reference_coverage(prefix(day, 7), [first, during], now), 40)
            day.times[4:] += 1
            self.assertEqual(remaining(day, [first, now])[4][side], [])
            self.assertEqual(reference_coverage(prefix(day, 7), [first], now), 0)

    def test_old_range_formed_at_first_close_is_known(self):
        day = market([310, 240, 180, 235, 270, 270, 280])
        signals = [(0, 1, 3, -1, 130), (2, 3, 5, 1, 90)]
        self.assertEqual(remaining(day, signals)[2][1], [(190, 300)])
        self.assertEqual(reference_coverage(prefix(day, 5), signals[:1], signals[1]), 80)

    def test_population_bands_use_only_closed_prices(self):
        day = market([10000+i*i for i in range(31)])
        e = (21, 22, 25, 1, 135)
        before = snapshot(prefix(day, 22), e, before=True)
        now = snapshot(day, e, moments(day.q.close))
        self.assertEqual(now, snapshot(prefix(day, 25), e))
        self.assertAlmostEqual(now["half_end"], 2*np.std(day.q.close[5:25]))
        self.assertAlmostEqual(now["middle_start"], np.mean(day.q.close[2:22]))
        self.assertAlmostEqual(now["tracking"], (now["middle_end"]-now["middle_start"])/135)
        day.q.close[25:] += 800
        self.assertEqual(now, snapshot(day, e, moments(day.q.close)))
        day.q.close[22:25] += 400
        self.assertEqual(before, snapshot(day, e, moments(day.q.close), before=True))
        self.assertNotEqual(now, snapshot(day, e))

    def test_warmup_gap_and_zero_width_never_force_an_entry_or_a_direction(self):
        day = market(range(10000, 10035))
        e = (19, 20, 22, 1, 2)
        self.assertIsNotNone(snapshot(day, e))
        self.assertIsNone(snapshot(day, e, before=True))
        day.times[9:] += 1
        self.assertIsNone(snapshot(day, e))
        self.assertIsNone(snapshot(market([30000]*35), e))

    def test_no_eval_outcomes_used_and_missing_bands_preserve_benchmark(self):
        train = [row(i, 1 if i < 23 else -1) for i in range(40)]
        test = [row(1, -1), row(20, 1), dict(row(8, 1), band=None, before=None)]
        old, pred = predict(train, test)
        alt, other = predict(train, [dict(t, result=-t["result"]) for t in test])
        self.assertEqual(old, alt)
        for key in pred:
            np.testing.assert_array_equal(pred[key], other[key])
            self.assertEqual(pred[key][-1], pred[key.split("_")[0]][-1])
        self.assertNotEqual(pred["base_joint"][0], pred["base"][0])

    def test_monthly_update_can_use_only_completed_months(self):
        train = [row(i, 1 if i < 23 else -1) for i in range(40)]
        test = [row(9, 1), row(5, -1), row(1, 1)]
        months = np.array(["2026-01", "2026-01", "2026-02"])
        old = walk_forward(train, test, months)
        test[0]["result"] = -1
        other = walk_forward(train, test, months)
        self.assertEqual(old["weights"]["2026-01"], other["weights"]["2026-01"])
        self.assertNotEqual(old["weights"]["2026-02"], other["weights"]["2026-02"])
        self.assertEqual(old["weights"]["2026-02"]["history"], 42)

    def test_unresolved_stays_out_of_both_scores(self):
        items = {"base": np.array([.6, .2, .4]), "base_joint": np.array([.4, .6, .9])}
        out = compare(items, [1, 1, 0], np.array(["2026-01"]*3), [150, 210, 500])["base_joint"]["total"]
        self.assertEqual((out["fixed"], out["spoiled"], out["pending"]), (1, 1, 1))
        self.assertEqual((out["distance"], out["right_distance"]), (360, 210))
        self.assertEqual((out["fixed_distance"], out["spoiled_distance"]), (210, 150))
        self.assertAlmostEqual(out["brier"], .26)
