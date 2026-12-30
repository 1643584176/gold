import unittest
from datetime import datetime, timedelta

from strategies.m1_first_breakout import fill, first, holds, record, stats
from strategies.m1_market import prefix, session


def example(side=1, gap=None, held=True):
    start = datetime.fromisoformat("2026-12-22T19:20:00+00:00")
    rows = []
    for i in range(127):
        stamp = start+timedelta(minutes=i+int(gap is not None and i >= gap))
        width = 2 if i < 60 else 1
        close = 2000
        if i >= 120:
            close += side*(2 if i == 120 else 1.5 if held else 1)
            width = 3
        rows.append([stamp.isoformat(), 2000, 2000+width, 2000-width, close, 1, 20])
    rows.append(["2026-12-22T21:30:00+00:00", 2003, 2003, 2003, 2003, 1, 20])
    return session(rows)


class BreakoutTest(unittest.TestCase):
    def test_windows_exclude_break_and_wait_uses_frozen_level(self):
        for d in (1, -1):
            day = example(d)
            event = first(day)
            self.assertEqual(event, (120, d, 200000+d*100, 400, 200))
            self.assertIsNone(first(prefix(day, 120)))
            self.assertEqual(first(prefix(day, 121)), event)
            self.assertTrue(holds(prefix(day, 122), event))
            self.assertEqual(fill(day, event)[0], 121)
            self.assertEqual(fill(day, event, True)[0], 122)

    def test_touch_is_not_a_hold_and_skipped_trade_counts_zero(self):
        day = example(held=False)
        event = first(day)
        self.assertIsNone(fill(day, event, True))
        direct = record(day, fill(day, event), None)
        row = dict(direct=direct, wait=None, base_net=None)
        result = stats([row], "wait")
        self.assertEqual((result["events"], result["trades"], result["net"]), (1, 0, 0))
        self.assertEqual(result["skip_effect"], -direct["net"])

    def test_gap_resets_window_and_invalidates_wait(self):
        self.assertIsNone(first(example(gap=80)))
        day = example(gap=121)
        event = first(day)
        self.assertFalse(holds(day, event))
        self.assertEqual(fill(day, event)[0], 121)
        reset = example(gap=1)
        reset.q.close[121] = reset.q.high[121] = 200400
        self.assertEqual(first(reset).bar, 121)

    def test_cutoff_and_stop(self):
        day = example()
        event = first(day)
        self.assertFalse(holds(day._replace(cutoff=122), event))
        self.assertIsNone(first(day._replace(cutoff=121)))
        day.q.low[123] = 198000
        trade = fill(day, event)
        self.assertEqual(trade[4], 123)
        result = record(day, trade, [(123, 1, None, None, 125)])
        self.assertTrue(result["overlap"])
        self.assertFalse(result["busy"])
        self.assertEqual(result["before"], -1200)
        self.assertLess(result["net"], result["before"])
        self.assertEqual(result["gross"]-result["net"], 1200)

    def test_controls_use_the_same_entry_and_independent_stops(self):
        day = example(-1)
        day.q.low[123] = 198000
        event = first(day)
        trade = record(day, fill(day, event), None)
        row = dict(side=-1, direct=trade, wait=None, base_net=None)
        direct = stats([row], "direct")
        self.assertEqual(direct["short"], trade["net"])
        self.assertEqual(direct["long"], trade["opposite"])
        self.assertNotEqual(direct["short"], direct["long"])
        self.assertEqual(stats([row], "wait")["long"], 0)

    def test_first_event_only_and_no_execution_at_invalid_open(self):
        day = example()
        day.q.close[120] = 200100
        day.q.close[124] = 200400
        day.q.high[124] = 200400
        self.assertEqual(first(day).bar, 124)
        day.q.op[125] = 198000
        self.assertIsNone(fill(day, first(day)))
