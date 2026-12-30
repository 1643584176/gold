import unittest
from copy import deepcopy

from strategies.m1_market import prefix, session
from strategies.m1_execution import order
from strategies.m1_stop_pair import levels, path, retry_timing
from strategies.m1_stop_pair_scores import predict, reversal_contrast, score, target


def sample(moves):
    rows = []
    for i, value in enumerate(moves):
        price = 2000+value/100
        rows.append([f"2024-06-03T06:{i:02}:00+00:00", price, price, price, price, 1, 30])
    return session(rows)._replace(cutoff=len(rows)-1)


class StopPairTest(unittest.TestCase):
    def test_signal_projection_retains_anchored_stop_and_switches_bid_ask(self):
        day = sample([0, 150, 40, 145, 1000, -900])
        for side, stop, reverse in ((1, 200045, 200275), (-1, 200275, 200045)):
            args = 4, side, stop, 100, 800
            result = levels(day, *args)
            self.assertEqual(result, levels(prefix(day, 4), *args))
            self.assertEqual(result["radius"], 100)
            self.assertEqual(result["inverse"]["stop"], reverse)
            low, high = result["original"], result["inverse"]
            if side < 0:
                low, high = high, low
            self.assertEqual((low["bid"], high["bid"]), (200045, 200245))
            self.assertEqual((low["state"], high["state"]), ("far", "between"))
            self.assertEqual(low["confirmed"], day.q.stamps[3])

    def test_gap_discards_old_extremes_and_equality_is_separate(self):
        day = sample([0, 150, 40, 145, 210])
        self.assertEqual(levels(day, 4, 1, 200040, 100, 800)["original"]["state"], "at")
        day.times[3:] += 1
        info = levels(day, 4, 1, 200040, 100, 800)
        self.assertEqual([info[k]["state"] for k in ("original", "inverse")], ["missing"]*2)

    def test_short_hit_uses_previous_spread_then_other_stop_touches(self):
        day = sample([0, 20, 60, -100, 0])
        day.q.spread[1] = 70
        info = levels(day, 1, 1, 199900, 100, 800)
        result = path(day, 1, 1, info)
        self.assertEqual((result["first"], result["inverse_bar"], result["both"]),
                         ("inverse", 2, True))
        result = path(day, 1, -1, levels(day, 1, -1, 200130, 100, 800))
        self.assertEqual((result["first"], result["both"]), ("original", True))

    def test_gap_only_censors_unfinished_questions(self):
        for start, expected in [(1, ("gap", None)), (2, ("original", None)), (3, ("original", True))]:
            day = sample([0, -100, 100, 0, 0])
            day.times[start:] += 2
            result = path(day, 1, 1, levels(day, 1, 1, 199900, 100, 800))
            self.assertEqual((result["first"], result["both"]), expected)

    def test_cutoff_extremes_and_same_bar_order_are_not_used(self):
        day = sample([0, 0, 0, -200])
        info = levels(day, 1, 1, 199900, 100, 800)
        outcome = path(day, 1, 1, info)
        self.assertEqual(outcome["first"], "none")
        self.assertIsNone(target(outcome, "both"))
        day.q.low[2] -= 100
        day.q.high[2] += 100
        outcome = path(day, 1, 1, info)
        self.assertEqual(outcome["first"], "same")
        self.assertIsNone(target(outcome, "direction"))
        self.assertIsNone(target(outcome, "first"))

    def test_entry_bar_touch_is_not_known_at_retry_signal(self):
        day = sample([0, -100, 0, 0, 100, 0])
        first = order(day, 1, 1, distance=100)
        second = order(day, 3, 1, distance=100)
        for j, label in [(2, "before"), (3, "entry_bar"), (4, "later")]:
            outcome = dict(first="original", both=True, inverse_bar=j)
            self.assertEqual(retry_timing(day, (first, second), (), outcome)["timing"], label)
            self.assertEqual(retry_timing(day, (first,), (), outcome)["timing"], "no_retry")

    def test_predictions_do_not_depend_on_any_test_year_outcomes(self):
        info = levels(sample([0, 100, 0, 0]), 3, 1, 199900, 100, 800)
        rows = [dict(date=f"{y}-01-0{i+1}", first=key, both=b, levels=info,
                     first_delta=i*100, day_delta=-i*100)
                for y in (2019, 2020) for i, (key, b) in enumerate(
                    [("original", False), ("inverse", True), ("none", None), ("gap", None)])]
        fits = predict(rows)
        self.assertEqual(fits[2020]["direction"]["n"], 2)
        self.assertEqual(fits[2020]["first"]["n"], 3)
        self.assertEqual(score(rows[4:], "any", False)["n"], 3)
        self.assertEqual(score(rows[4:], "day_delta", False)["n"], 4)
        before = deepcopy(rows[-1]["predictions"])
        rows[4].update(first="inverse", both=True, day_delta=90000)
        predict(rows)
        self.assertEqual(rows[-1]["predictions"], before)
        self.assertAlmostEqual(sum(before["first"]["pivots"]), 1)

    def test_unmatched_stratum_is_excluded_from_adjusted_contrast(self):
        rows = [dict(date="2022-01-01", first="original", side=s, both=b,
                     levels=dict(radius=100, unit=100, original=dict(state=state)))
                for s, b, state in [(1, True, "far"), (1, False, "between"), (-1, True, "between")]]
        result = reversal_contrast(rows)
        self.assertAlmostEqual(result["raw"], -50)
        self.assertAlmostEqual(result["adjusted"], -100)
