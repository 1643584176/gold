import unittest
from collections import Counter
from datetime import datetime, timezone, timedelta

import numpy as np

from strategies.m1_macro_events import NY, LONDON, clock, exposure, matching, releases, value_at, window
from strategies.m1_market import Day, QuoteBlock


class MacroTests(unittest.TestCase):
    def test_clocks_account_for_different_transition_weeks(self):
        for date, hour, raw in (("2024-01-31", 21, 19), ("2024-03-20", 20, 18),
                                ("2024-09-18", 21, 18), ("2024-11-01", 20, 18)):
            local = datetime.fromisoformat(date+"T14:00").replace(tzinfo=NY)
            self.assertEqual(clock(local), hour*60)
            self.assertEqual(clock(local, timezone.utc), raw*60)
        self.assertEqual(clock(datetime(2025, 5, 8, 12, 2, tzinfo=LONDON)), 14*60+2)

    def test_calendar_regular_meetings_and_exceptions(self):
        events = list(releases())
        self.assertEqual(Counter(k for k, _, _ in events), dict(BoE=56, FOMC=55, CPI=83, Jobs=83))
        self.assertEqual(len({(k, t.date()) for k, t, _ in events}), len(events))
        uk = {str(t.date()): (t.hour, t.minute, bp) for k, t, bp in events if k == "BoE"}
        self.assertEqual(uk["2025-05-08"], (12, 2, -25))
        self.assertEqual(uk["2022-09-22"], (12, 0, 50))
        self.assertNotIn("2022-09-15", uk)
        self.assertEqual(sum(v[0] == 7 for v in uk.values()), 3)

    def test_no_interpolation_or_use_of_an_incomplete_window(self):
        price = np.array([10000, 10020, 10015, 10035])
        q = QuoteBlock(list("abcd"), price, price+1, price-1, price, price*0+20)
        day = Day("2026-10-06", q, np.array([10, 11, 12, 14]), 2, "d")
        self.assertEqual(window(day, 11, 2), dict(cents=7, bps=7., change=15))
        self.assertIsNone(window(day, 11, 3))
        self.assertIsNone(window(day, 14, 1))
        self.assertIsNone(window(day, 10, 1))

    def test_control_uses_same_local_hour_and_excludes_nearby_events(self):
        t = datetime(2024, 3, 13, 14, tzinfo=NY)
        nearby = (t+timedelta(days=7, minutes=60)).astimezone(timezone.utc)
        refs = list(matching(t, [nearby]))
        self.assertTrue(all(r.hour == 14 and r.weekday() == t.weekday() for r in refs))
        self.assertEqual(len(refs), 3)
        self.assertNotIn(t+timedelta(days=7), refs)
        self.assertNotEqual(refs[0].utcoffset(), t.utcoffset())

    def test_touch_in_announcement_bar_is_not_prior_exposure(self):
        stamp = "2025-03-19T20:00:00+00:00"
        row = dict(touch=dict(bar=stamp), cash=-100, risk=200)
        plans = [("2025-03-19T10:00:00+00:00", stamp)]
        self.assertFalse(exposure(row, plans, 1200)["exposed_loss"])
        row["touch"]["bar"] = "2025-03-19T19:59:00+00:00"
        self.assertTrue(exposure(row, plans, 1200)["exposed_loss"])
        self.assertFalse(exposure(row, plans, 1201)["crossing"])

    def test_stop_removes_subsequent_floating_marks(self):
        trades = [(1, 1, 1000, 930, 2, 930, None, np.array([200])),
                  (4, -1, 2000, 2100, 5, 1950, None, np.array([2400]))]
        self.assertEqual([value_at(trades, j) for j in range(6)], [0, 200, -2000, -2000, 400, -1600])
