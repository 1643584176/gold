import unittest
from datetime import datetime, timedelta, timezone

import numpy as np

from strategies.m1_market import Day, QuoteBlock, prefix
from strategies.m1_baseline import context, leg_context


def session(side=1):
    t = datetime(2026, 1, 5, 6, tzinfo=timezone.utc)
    stamps = [(t+timedelta(minutes=i)).isoformat() for i in range(160)]
    price = np.full(160, 200000)
    price[145:150] += side*np.array([50, 100, 150, 250, 400])
    op = np.r_[price[0], price[:-1]]
    q = QuoteBlock(stamps, op, np.maximum(op, price)+10, np.minimum(op, price)-10,
                   price, np.full(160, 20))
    return Day("2026-01-05", q, np.arange(360, 520), 159, stamps[-1])


class SprintLocationTest(unittest.TestCase):
    def test_symmetric_range_excludes_sprint_and_pending_candle(self):
        for d in (1, -1):
            day = session(d)
            prior = context(day, 150, d)
            self.assertEqual(prior["group"], "fresh")
            self.assertEqual(prior["edge"], d*200000+10)
            day.q.high[150:] += 5000
            day.q.low[150:] -= 5000
            self.assertEqual(prior, context(day, 150, d))
            self.assertEqual(prior, context(prefix(day, 150), 150, d))

    def test_inside_and_extended_are_different(self):
        for d in (1, -1):
            day = session(d)
            favorable = day.q.high if d > 0 else day.q.low
            opposite = day.q.low if d > 0 else day.q.high
            favorable[100] += 450*d
            self.assertEqual(context(day, 150, d)["group"], "inside")
            opposite[100] -= 1100*d
            self.assertEqual(context(day, 150, d)["group"], "extended")

    def test_missing_minutes_or_insufficient_history_skip_setup(self):
        day = session()
        self.assertIsNone(context(day, 150, 1, 180))
        day.times[120:] += 1
        self.assertIsNone(context(day, 150, 1))
        self.assertIsNone(leg_context(day, 150, 1))

    def test_shortest_leg_uses_completed_move(self):
        day = session()
        # At $2,004 a quarter of the stop is $2.505. The last two
        # bars moved only $2.50, so the preceding bar is needed.
        leg = leg_context(day, 150, 1)
        self.assertEqual(leg["minutes"], 3)
        self.assertTrue(leg["efficient"])
        self.assertEqual(leg, leg_context(prefix(day, 150), 150, 1))
