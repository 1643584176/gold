import unittest
from datetime import date, timedelta
from itertools import product
from types import SimpleNamespace

import numpy as np

from strategies.m1_pass_capacity import unlimited
from strategies.m1_weave_capacity import (backward, extra_curve, grids, mask, persistence,
                                          previous_capacity, quotes, verify_extra)


class EntryCapacityTest(unittest.TestCase):
    def test_prior_uses_fourteen_calendar_days_without_the_opening_date(self):
        rows = {"2025-01-01": {"a": 100}, "2025-01-02": {"a": 20},
                "2025-01-15": {"a": 50}, "2025-01-16": {"a": 999}}
        self.assertIsNone(previous_capacity(rows, "2025-01-14", "a"))
        self.assertEqual(previous_capacity(rows, "2025-01-15T21:00", "a"), 120)
        self.assertEqual(previous_capacity(rows, "2025-01-16", "a"), 70)
        del rows["2025-01-16"]
        self.assertEqual(previous_capacity(rows, "2025-01-16", "a"), 70)

    def test_old_shortage_cannot_take_credit_for_the_onset_of_a_new_run(self):
        def stamp(n):
            return (date(2025, 1, 1)+timedelta(days=n)).isoformat()

        rows = {stamp(i*14): {"x": v} for i, v in enumerate([1000000, 20, 30, 2000000])}
        ledger = [[stamp(14*i), stamp(14*i+13), "failed_timeout", 0] for i in range(4)]
        ledger.append([stamp(56), stamp(58), "pending", 0])
        result = persistence(rows, ledger, "x")
        self.assertEqual(result["tally"]["normal_onset"], 1)
        self.assertEqual(result["tally"]["low_onset"], 0)
        self.assertEqual(result["tally"]["low_short"], 1)
        self.assertEqual(len(result["samples"]), 3)

    def test_mask_preserves_direction_and_never_opens_at_cutoff(self):
        self.assertEqual(mask(5, [(1, 1), (1, 1), (2, -1), (4, 1), (4, -1)]),
                         [1, -1, 0, 2, 0])
        for bad in [(0, 1), (5, 1), (1, 0)]:
            self.assertIsNone(mask(5, [bad]))

    def test_costs_use_previous_spread_and_both_fills(self):
        day = SimpleNamespace(q=SimpleNamespace(op=np.array([10, 100, 300]),
                                                spread=np.array([20, 40, 999])), cutoff=2)
        a, b = quotes(day, 20)
        self.assertEqual((a.tolist(), b.tolist()), ([150, 370], [70, 270]))
        self.assertEqual(20*unlimited(a, b, [1, 0]), 2400)

    def test_directed_bounds_match_exhaustive_trades_including_same_open_reversals(self):
        a, b = [120, 165, 105, 200, 90], [110, 145, 95, 175, 75]
        for rules in product((-1, 0, 1, 2), repeat=4):
            allowed = [*rules, 0]

            def brute(i):
                if i == len(a)-1:
                    return 0
                best = brute(i+1)
                for j in range(i+1, len(a)):
                    if allowed[i] in (1, 2):
                        best = max(best, b[j]-a[i]+brute(j))
                    if allowed[i] in (-1, 2):
                        best = max(best, b[i]-a[j]+brute(j))
                return best

            self.assertEqual(backward(a, b, allowed), brute(0))
            self.assertEqual(unlimited(np.array(a), np.array(b), allowed), brute(0))

    def test_full_and_reduced_entries_are_unioned_and_checked_against_signals(self):
        day = SimpleNamespace(q=SimpleNamespace(stamps=list("abcdef")), cutoff=5)
        profile = dict(events={"d": dict(k=3, side=-1)}, plans={"weave_apart": dict(
            full={"c": [1], "d": [-1]}, reduced={"b": [1]}, eligible=["d"])})
        gate = dict(events={"b": dict(first=1, pullback=3, side=-1,
                                      opens=dict(first="b", pullback="d"))})
        result = grids(day, [(1, 1)], profile, gate)
        self.assertEqual(result["booked"], {(1, 1), (2, 1), (3, -1)})
        self.assertEqual(result["expanded"], result["booked"] | {(1, -1)})
        profile["plans"]["weave_apart"]["full"]["e"] = [-1]
        self.assertIsNone(grids(day, [(1, 1)], profile, gate))

    def test_free_and_paid_entries_share_a_budget_across_days_but_no_position(self):
        first = np.array([100, 150, 100, 200])
        second = np.array([3000, 2920, 3050])
        markets = [(first+5, first, {1}), (second+5, second, {0})]
        # Free: 45+75. Added: 125 then 95 then 45. No overnight jump.
        self.assertEqual(extra_curve(markets, 370*20), [120*20, 245*20, 340*20, 385*20])
        self.assertEqual(extra_curve(markets, 245*20), [120*20, 245*20])
        self.assertEqual(verify_extra(markets, 3), extra_curve(markets, 370*20))

    def test_budget_counts_only_new_entries_in_any_order(self):
        a = np.array([120, 165, 105, 200, 90, 130])
        b = a-np.array([10, 20, 10, 25, 15, 5])
        for allowed in product((0, 1), repeat=len(a)-1):
            markets = [(a, b, {i for i, v in enumerate(allowed) if v})]
            curve = extra_curve(markets, 10**9)
            self.assertEqual(verify_extra(markets, len(curve)-1), curve)
            self.assertEqual(curve[-1], 20*unlimited(a, b))
