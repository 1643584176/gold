import unittest

import numpy as np

from strategies.m1_market import prefix
from strategies.m1_prior_excursion import band, paths, scan, variants
from strategies.m1_prior_review import breakdown, pair_effects
from test_m1_intraday_wave import day_with


def sample(values):
    return day_with(values, n=len(values)+2)


class PriorExcursionTest(unittest.TestCase):
    def test_no_singleton_or_disjoint_tie(self):
        self.assertIsNone(band(np.array([5]), 5))
        self.assertIsNone(band(np.array([5, 10]), 5))
        self.assertIsNone(band(np.array([5, 5, 15, 15]), 5))
        self.assertEqual(band(np.array([5, 7]), 5), dict(lower=3, upper=10, count=2, width=5))

    def test_band_is_frozen_before_exit_even_if_spread_jumps(self):
        day = sample([0, 0, 400, -400, -399, 0])
        day.q.spread[2] = 999
        row = scan(day, verify=True)[0]
        self.assertEqual(row["band"]["width"], 400)
        self.assertEqual((row["first"], row["pullback"]), (3, 5))
        self.assertEqual(row["advance"], 0)
        self.assertEqual(row["state"], "fresh")

    def test_first_trigger_cannot_rely_on_its_own_future_move(self):
        for side in (1, -1):
            day = sample([side*i for i in (0, 0, 400, 1300, 1300, 1300, 1300, 0, 1300, 1900, 1400)])
            old, new = [variants(r) for r in scan(day, verify=True)]
            self.assertEqual((old["result"], old["aligned"]), ("moved", 8))
            self.assertEqual((new["first"], new["shift"], new["aligned"]), (10, 10, 10))
            self.assertEqual(new["select_first"], 10)
            self.assertNotIn("known_first", old)
            self.assertEqual(new["known_pullback"], 11)
            self.assertEqual(new["side"], side)
            self.assertEqual(new["result"], "short")
            self.assertEqual(new["prior"], old["first"])

    def test_opposite_exit_does_not_qualify_as_aligned(self):
        day = sample([0, 0, 400, 1300, 1300, 1300, 1300, 0, 1300, 700, 1300])
        row = variants(scan(day)[1])
        self.assertEqual((row["same"], row["shift"], row["aligned"]), (False, 10, 11))
        self.assertNotIn("select_first", row)

    def test_short_or_stayed_waits_for_a_return_and_never_overlaps(self):
        day = sample([0, 0, 400, 1200, 0, 400, 10, 450, 0])
        rows = scan(day)
        self.assertEqual([r["state"] for r in rows], ["fresh", "stayed", "short"])
        self.assertEqual([r["shift"] for r in rows], [5, 7, 9])
        self.assertEqual([r["first"] for r in rows], [3, 6, 8])

    def test_every_truncated_day_yields_the_same_orders_up_to_that_open(self):
        day = sample([0, 0, 400, 1300, 1300, 1300, 1300, 0, 1300, 1900, 1400, 600, 0])
        orders = paths([variants(r) for r in scan(day)])
        for i in range(1, day.cutoff):
            truncated = paths([variants(r) for r in scan(prefix(day, i))])
            for m, signals in orders.items():
                self.assertEqual(truncated[m], {k: v for k, v in signals.items() if k <= i})

    def test_missing_minute_cancels_old_state_and_new_session_rebuilds_profile(self):
        day = sample([0, 0, 400, 1200, 0, 400, 700, 0, 0, 500, 700])
        day.times[7:] += 2
        rows = scan(day, verify=True)
        self.assertEqual([r["end"] for r in rows], ["return", "gap", "cutoff"])
        self.assertEqual((rows[-1]["start"], rows[-1]["state"]), (7, "fresh"))
        self.assertNotIn("pullback", rows[-1])
        self.assertNotIn("shift", rows[-1])
        self.assertNotIn("aligned", rows[1])

    def test_missing_execution_quote_and_cutoff_are_not_tradeable(self):
        day = sample([0, 0, 400, 100])
        day.times[3:] += 2
        self.assertEqual(scan(day), [])
        day = day_with([0, 0, 400, 0], n=4)
        self.assertEqual(scan(day), [])

    def test_breakdown_separates_signals_and_fills(self):
        info = dict(x=dict(first=2, shift=2, state="moved", end="cutoff"),
                    y=dict(first=3, shift=5, state="fresh", end="return"))
        attempts = dict(x=dict(access="filled", pnl=340), y=dict(access="extra"))
        report = breakdown(info, attempts, "shift")
        self.assertEqual(report["timing"], {"direct": {"count": 1, "net": 340}})
        self.assertEqual(report["access"], {"filled": 1, "extra": 1})

    def test_pair_effects_do_not_assign_missing_orders_to_price_improvement(self):
        first = dict(x=dict(access="filled", pnl=-900), y=dict(access="filled", pnl=400))
        wait = dict(x=dict(access="filled", same=True, price_cost=-10, early_pnl=-900, pnl=25),
                    y=dict(access="extra"), z=dict(access="filled", pnl=20))
        result = pair_effects(first, wait)
        self.assertEqual(result["matched"]["x"], dict(entry=200, exit=725, delta=925))
        self.assertEqual(result["missed"], {"y": 400})
        self.assertEqual(result["new"], {"z": 20})
        wait["x"]["same"] = False
        self.assertIsNone(pair_effects(first, wait))


if __name__ == "__main__":
    unittest.main()
