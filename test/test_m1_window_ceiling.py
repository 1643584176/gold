import unittest
from datetime import date, timedelta

import numpy as np

from strategies.m1_execution import diagnostic, order
from strategies.m1_market import Day, QuoteBlock
from strategies.m1_window_ceiling import disjoint, opportunity, rolling


def quotes(offset):
    stamp = (date(2024, 1, 1)+timedelta(days=offset)).isoformat()
    stamps = [f"{stamp}T07:0{i}:00+00:00" for i in range(5)]
    price = np.full(5, 200000)
    q = QuoteBlock(stamps, price, price+10, price-10, price, np.full(5, 20))
    day = Day(stamp, q, np.arange(420, 425), 4, stamps[-1])
    return day, {"base": [list(t) for t in diagnostic(day, (order(day, 1, 1),))]}


class WindowTest(unittest.TestCase):
    def test_same_exit_day_cannot_be_reused(self):
        a = ("2026-01-01", "2026-01-04", "target_reached", 1000000)
        b = ("2026-01-04", "2026-01-07", "target_reached", 1000000)
        c = ("2026-01-05", "2026-01-08", "target_reached", 1000000)
        blocked = ("2026-01-02", "2026-01-15", "failed_timeout", 999999)
        free = ("2026-01-09", "2026-01-22", "failed_timeout", 888888)
        self.assertEqual(disjoint([c, b, a]), [a, c])
        self.assertEqual(opportunity([b, c, a, blocked, free]), (5, 3, 2, free))
        self.assertEqual(opportunity([a, b, c, blocked]), (4, 3, 2, None))

    def test_calendar_expiry_and_incomplete_tail(self):
        rows = rolling([quotes(i) for i in (0, 2, 13, 15)], modes=("base",))["base"]
        self.assertEqual([a[0][:10] for a in rows], ["2024-01-01", "2024-01-03"])
        self.assertEqual([a[7] for a in rows], [3, 3])
        self.assertEqual(opportunity(rows), (2, 0, 0, rows[0]))

    def test_duplicate_day_is_rejected(self):
        self.assertIsNone(rolling([quotes(0), quotes(0)]))

    def test_extra_cost_is_per_ounce_on_every_trade(self):
        records = [quotes(i) for i in (0, 2, 13, 15)]
        base = rolling(records, modes=("base",))["base"]
        stressed = rolling(records, modes=("base",), cost=20)["base"]
        for ref, row in zip(base, stressed, strict=True):
            self.assertEqual(row[3], ref[3]-400*ref[7])
