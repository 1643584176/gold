import unittest
from datetime import datetime, timedelta, timezone

import numpy as np

from strategies.m1_market import Day, QuoteBlock, prefix
from strategies.m1_execution import order
from strategies.m1_baseline import combine, enter, opportunities


def session(d=1):
    start = datetime(2026, 1, 5, 6, tzinfo=timezone.utc)
    stamps = [(start+timedelta(minutes=i)).isoformat() for i in range(90)]
    close = np.full(90, 200000)
    close[2:8] += d*np.array([-100, -250, -400, -275, 125, 500])
    close[8] -= d*800
    close[9:] += d*900
    op = np.r_[close[0], close[:-1]]
    q = QuoteBlock(stamps, op, np.maximum(op, close)+1, np.minimum(op, close)-1,
                   close, np.full(90, 20))
    return Day("2026-01-05", q, np.arange(360, 450), 89, stamps[-1])


class ExcursionTest(unittest.TestCase):

    def test_fills_follow_completed_quotes_in_either_direction(self):
        for d in (1, -1):
            day = session(d)
            slots = opportunities(day, 2, d)
            self.assertEqual(slots, {"dip": (4, "dip"), "race": (4, "dip"),
                                     "recover": (6, "recover"), "break": (7, "break")})
            for rule, (k, reason) in slots.items():
                self.assertEqual(opportunities(prefix(day, k), 2, d)[rule], (k, reason))
                self.assertNotIn(rule, opportunities(prefix(day, k-1), 2, d))
            original = order(day, 2, d)
            late = enter(day, (original,), 0, 4)
            self.assertEqual(late[0][3:5], original[3:5])
            self.assertNotEqual(enter(day, (original,), 0, 4, fixed=False)[0][3], original[3])

    def test_timeout_waits_for_fresh_quote(self):
        day = session()
        day.q.close[:] = 200000
        day.times[62:] += 2
        self.assertEqual(set(opportunities(day, 2, 1).values()), {(63, "timeout")})

    def test_combination_rejects_a_changed_first_stop(self):
        first = ["2026-01-05T06:01", "2026-01-05T07:00", 1, -20000, 500]
        later = ["2026-01-05T07:40", "2026-01-05T21:30", 1, 40000, 42000]
        changed = ["2026-01-05T06:05", first[1], 1, -15000, 700, 198000]
        row = dict(base=[first, later], fast4=[changed, later+[197000]])
        replacement = ["2026-01-05T07:48", later[1], 1, 41000, 43000, 197000]
        self.assertEqual(combine(row, [first+[198000], replacement]), [changed, replacement])
        changed[1] = "2026-01-05T07:02"
        self.assertIsNone(combine(row, [first+[198000], replacement]))
