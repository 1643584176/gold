import unittest
from types import SimpleNamespace

import numpy as np

from strategies.m1_retrace_attribution import (
    accounts, boundary_mark, close_mark, describe, exit_trade, first_events, recovery,
)
from strategies.m1_accounts import INITIAL, TARGET


class AttributionTest(unittest.TestCase):
    def test_first_aligned_event_does_not_depend_on_result(self):
        def point(bar, state):
            return dict(times=dict(reversal=bar), states=dict(reversal=(state, "entry")))
        points = [point("a", "opposed"), point("b", "aligned"), point("c", "aligned")]
        events = [dict(bar=b, end=end) for b, end in zip("abc", ("extend", "gap", "recover"))]
        self.assertEqual(first_events(points[::-1], events), {"entry": events[1]})

    def test_short_uses_current_spread_and_remaining_costs(self):
        q = SimpleNamespace(close=[10000, 10100], spread=[21, 30])
        self.assertEqual(close_mark(q, 1, 1, 10000), 1400)
        self.assertEqual(close_mark(q, 1, -1, 10230), 1400)

    def test_exit_bar_is_after_even_when_close_hits_exactly(self):
        for side in (-1, 1):
            close = 1000+side*np.array([10, 0, -10, 10, 12])
            self.assertEqual(recovery(close, 1, 3, side, close[0]), ("after", 3))
            self.assertEqual(recovery(close, 1, 4, side, close[0]), ("held", 3))
            self.assertEqual(recovery(close[:3], 1, 4, side, close[0]), (None, None))

    def test_target_signal_exits_next_open_before_planned_stop(self):
        trade = (1, 1, 1000, 900, 4, 900, np.array([990, 990, 1050, 1080, 910]),
                 np.array([900, 1000, 1200]))
        actual, why = exit_trade(None, trade, TARGET-1000)
        self.assertEqual((actual[4], actual[5], why), (3, 1080, "target_signal"))

    def test_no_second_mark_at_or_after_exit_or_on_censoring(self):
        q = SimpleNamespace(close=[100, 140, 120, 110], spread=[20]*4)
        e = dict(end="extend", side=1, elapsed=2)
        self.assertEqual(boundary_mark(q, 1, 4, e, 100), -400)
        self.assertIsNone(boundary_mark(q, 1, 3, e, 100))
        self.assertIsNone(boundary_mark(q, 1, 4, dict(e, end="gap"), 100))

    def test_balance_includes_micro_fills_and_resets(self):
        fills = [dict(entry=s, exit=s, pnl=v, ounces=o)
                 for s, v, o in [("a", 120, 20), ("b", -15, 1), ("c", 70, 20)]]
        book = [[["a", "b", "failed_timeout", 105, 2], ["c", "d", "pending", 70, 1]],
                {"a": 120, "b": -15, "c": 70}]
        result = accounts(fills, book)
        self.assertEqual(result["b"]["balance"], INITIAL+120)
        self.assertEqual(result["c"]["balance"], INITIAL)
        self.assertIsNone(accounts(fills[:-1], book))

    def test_top_five_are_net_days(self):
        rows = [dict(bar=d, delta=v, account="one", mark=10, pnl=10+v)
                for d, v in zip("aabcdef", [200, -199, 3, 4, 5, 6, -21])]
        report = describe(rows)
        self.assertEqual((report["ex_top5"], report["lost_profit"]), (-21, 2))
        self.assertEqual(report["closed"]-report["marked"], report["delta"])
