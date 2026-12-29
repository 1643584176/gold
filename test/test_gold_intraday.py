import unittest

from strategies.gold_intraday import Bar, Fill, Gate, GoldStrategy, Intent, Strategy, cutoff, metrics


DAY = "2024-03-05"


def bar(minute, price=200000, *, low=None, high=None, close=None, day=DAY, spread=20):
    return Bar(day, minute, price, high or price, low or price, close or price, spread)


def warmed(**kwargs):
    engine = Strategy(**kwargs)
    engine.history.extend([(200000, 200100, 1800)]*20)
    engine.on_bar(bar(0))
    return engine


class GoldTests(unittest.TestCase):
    def test_fresh_signal_then_entry_minute_stop(self):
        s = warmed()
        for i in range(240, 359):
            s.on_bar(bar(i, 200000+3*(i-240)))
        self.assertIsNone(s.position)
        intent = s.on_bar(bar(359, 200357, close=200600, high=200600))
        self.assertEqual(intent, Intent(DAY, 360, 1, 199597, 1, True))
        self.assertIsNone(s.position)
        fill = s.on_bar(bar(360, 200600, low=199500))
        self.assertIsInstance(fill, Fill)
        self.assertEqual((fill.entry, fill.price, fill.net), (200630, 199587, -21260))
        self.assertEqual(s.wait, 360)

    def test_no_order_on_flat_day_and_no_mandatory_late_trade(self):
        s = warmed()
        for i in range(1, 930):
            s.on_bar(bar(i))
        self.assertIsNone(s.on_bar(bar(930, high=200100, close=200100)))
        self.assertIsNone(s.pending)

    def test_short_gap_uses_ask_and_negative_slippage(self):
        s = warmed()
        s.pending = Intent(DAY, 1, -1, 201000, 1, False)
        s.on_bar(bar(1, spread=45))
        fill = s.on_bar(bar(2, 201200))
        self.assertEqual((fill.entry, fill.price, fill.net), (199990, 201255, -25700))

    def test_missing_minute_invalidates_entry_and_blocks_duplicate(self):
        s = warmed()
        s.pending = Intent(DAY, 1, 1, 199000, 1, False)
        s.on_bar(bar(2))
        self.assertIsNone(s.position)
        self.assertIsNone(s.pending)
        s.on_bar(bar(2))
        self.assertTrue(s.error)

    def test_prior_stop_bar_excluded_and_early_rebreak_cancels_retry(self):
        s = warmed()
        s.leg = 1
        s.pending = Intent(DAY, 1, 1, 199000, 1, True)
        s.on_bar(bar(1, low=198900, high=202000))
        for i in range(2, 32):
            s.on_bar(bar(i))
        self.assertEqual((s.box_high, s.box_low), (200000, 200000))
        s.on_bar(bar(32, 200100))
        s.on_bar(bar(33))
        s.on_bar(bar(34, 200100))
        for i in range(35, 40):
            s.on_bar(bar(i))
        self.assertIsNone(s.wait)
        self.assertIsNone(s.pending)

    def test_cutoff_uses_open_not_following_low(self):
        s = warmed()
        s.pending = Intent(DAY, 1, 1, 199000, 1, False)
        s.on_bar(bar(1))
        fill = s.on_bar(bar(cutoff(DAY), 200500, low=198000))
        self.assertEqual((fill.price, fill.reason, fill.net), (200490, "cutoff", 8800))

    def test_delay_and_missing_cutoff(self):
        s = warmed(delay=1)
        for i in range(240, 359):
            s.on_bar(bar(i, 200000+3*(i-240)))
        plan = s.on_bar(bar(359, 200357, close=200600, high=200600))
        self.assertEqual(plan.minute, 361)
        s.on_bar(bar(360))
        self.assertIsNone(s.position)
        s.on_bar(bar(361))
        fill = s.on_bar(bar(0, 198000, day="2024-03-06"))
        self.assertEqual((fill.reason, fill.price), ("missing_cutoff", 197990))

    def test_pause_ignores_single_great_day_and_expires_old_results(self):
        gate = Gate()
        for _ in range(251):
            gate.settle(-1, 1)
        gate.settle(100000, 1)
        self.assertFalse(gate.allowed)
        gate.settle(500, 1)
        self.assertTrue(gate.allowed)
        for _ in range(251):
            gate.settle(-1, 1)
        self.assertFalse(gate.allowed)

    def test_paused_signals_remain_virtual(self):
        s = GoldStrategy(stress=True)
        for model in s.models.values():
            model.history.extend([(200000, 200100, 1800)]*20)
        for i in range(240, 359):
            s.on_bar(bar(i, 200000+3*(i-240)))
        self.assertIsNone(s.on_bar(bar(359, 200357, close=200600, high=200600)))
        self.assertIsNone(s.pending)
        s.on_bar(bar(360, 200600, low=199500))
        self.assertIsNone(s.position)
        self.assertEqual(len(s.shadow.fills), 1)
        self.assertEqual(s.fills["normal"], [])

    def test_armed_session_uses_only_prior_days(self):
        s = GoldStrategy()
        for model in (s.paper, s.shadow):
            model.history.extend([(200000, 200100, 1800)]*20)
        for _ in range(252):
            s.gate.settle(1, 1)
        for i in range(240, 359):
            s.on_bar(bar(i, 200000+3*(i-240)))
        self.assertIsInstance(s.on_bar(bar(359, 200357, close=200600, high=200600)), Intent)
        fill = s.on_bar(bar(360, 200600, low=199500))
        self.assertEqual(s.fills["normal"], [fill])
        self.assertTrue(s.gate.allowed)
        s.on_bar(bar(0, day="2024-03-06"))
        self.assertFalse(s.gate.allowed)
        self.assertEqual(metrics([fill], "2024", "2025")["closed_dd"], -fill.net/100)

    def test_gap_or_wide_spread_rejects_order(self):
        for op, spread in ((201000, 20), (200000, 70)):
            s = warmed()
            s.previous = bar(0, spread=spread)
            s.pending = Intent(DAY, 1, 1, 199000, 1, False)
            s.on_bar(bar(1, op))
            self.assertEqual(s.stale, 1)
            self.assertIsNone(s.position)

    def test_reentry_only_after_four_closes_inside_or_later(self):
        s = warmed()
        s.leg = 1
        s.pending = Intent(DAY, 1, 1, 199000, 1, True)
        s.on_bar(bar(1, low=198900))
        for i in range(2, 32):
            s.on_bar(bar(i))
        s.on_bar(bar(32, 200100))
        for i in range(33, 36):
            self.assertIsNone(s.on_bar(bar(i)))
        self.assertEqual(s.on_bar(bar(36)).minute, 37)
        self.assertEqual(s.pending.leg, 2)

    def test_bad_ohlc_halts_without_new_signals(self):
        s = GoldStrategy()
        s.on_bar(bar(1, high=199999))
        self.assertTrue(s.error)
        self.assertIsNone(s.pending)
