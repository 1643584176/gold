import unittest

from strategies.m1_ftmo_breakout import TrendBreak, Window, simulate


SIGNAL = "2026-01-05T12:00:00+00:00"
ENTRY = "2026-01-05T12:01:00+00:00"
LATER = "2026-01-05T12:02:00+00:00"


class BreakoutTest(unittest.TestCase):
    def test_new_break_uses_previous_channel_and_rearms(self):
        channel = TrendBreak(2, 2)
        for i in range(2):
            self.assertEqual(channel.update(i, 101, 99, 100)[0], 0)
        self.assertEqual(channel.update(2, 103, 100, 102), (1, (103, 99)))
        self.assertEqual(channel.update(3, 105, 101, 104)[0], 0)
        self.assertEqual(channel.update(4, 105, 103, 104)[0], 0)
        self.assertEqual(channel.update(5, 107, 103, 106)[0], 1)

    def test_trend_rejects_countertrend_break(self):
        channel = TrendBreak(2, 2)
        for i in range(20):
            channel.update(i, 101 + i, 99 + i, 100 + i)
        self.assertEqual(channel.update(20, 116, 114, 115)[0], 0)

    def test_hybrid_priority_and_stop_ownership(self):
        a = Window("combined", "2026-01-01")
        a.decide(SIGNAL, 3000, 0.2, (1, 2900), True, None, -1, (3010, 2990))
        self.assertEqual(a.book.pending, (SIGNAL, 1, 2900))
        a.quote(ENTRY, 3000, 3001, 2999, 3000, 0.2)
        a.decide(ENTRY, 3000, 0.2, None, None, None, -1, (3010, 2990))
        self.assertEqual((a.source, a.book.side, a.book.stop), ("hybrid", 1, 2900))
        self.assertIsNone(a.book.pending)

    def test_short_trails_after_close_and_blocks_long(self):
        a = Window("combined", "2026-01-01")
        a.decide(SIGNAL, 3000, 0.2, None, False, None, -1, (3020, 2990))
        self.assertEqual(a.book.pending, (SIGNAL, -1, 3020.2))
        a.quote(ENTRY, 3000, 3010, 2995, 2998, 0.2)
        a.decide(ENTRY, 2998, 0.2, (1, 2900), True, None, 0, (3010, 2990))
        self.assertEqual(a.blocked, {ENTRY})
        self.assertEqual(a.book.stop, 3010.2)
        self.assertEqual(a.book.side, -1)
        self.assertIsNone(a.book.pending)
        a.quote(LATER, 3000, 3010, 2995, 2998, 0.2)
        self.assertEqual(a.sources, ["breakout"])
        self.assertEqual(a.book.side, 0)

    def test_window_excludes_next_bar_and_recent_is_partial(self):
        stamps = ("2025-12-31T23:00:00+00:00", "2026-03-31T22:59:00+00:00",
                  "2026-03-31T23:00:00+00:00")
        bars = [(s, 100, 101, 99, 100, 10, 20, 0) for s in stamps]
        accounts = simulate(bars, ("2026-01-01", "2026-02-01"))
        self.assertEqual(len(accounts), 6)
        for a in accounts[:3]:
            self.assertEqual((a.status, a.end), ("window_end", stamps[1]))
        for a in accounts[3:]:
            self.assertEqual((a.status, a.end), ("partial", stamps[2]))

    def test_stress_costs_are_charged_before_target_decision(self):
        for stress in (False, True):
            a = Window("breakout", "2026-01-01", stress)
            a.balance = 109900
            a.decide(SIGNAL, 3000, 0.2, None, False, None, 1, (3010, 2980))
            a.quote(ENTRY, 3000, 3011, 2999, 3010.4, 0.2)
            self.assertEqual(a.target_pending, not stress)
            self.assertEqual(a.balance, 109899 if stress else 109900)
