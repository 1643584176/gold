import unittest
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

from strategies.m1_ftmo_tactics import Conditions, TacticalStudy, can_resume, tighten


START = datetime(2026, 1, 5, 8, tzinfo=timezone.utc)
DAY = START.date().isoformat()
NONE = (0, None, 0)


def frame(i, price=100, high=None, low=None, close=None, side=0, ready=True):
    stamp = (START + timedelta(minutes=i)).isoformat()
    common = (stamp, price, price + 1 if high is None else high, price - 1 if low is None else low,
              price if close is None else close, 0.2, 0.2, None, False, None)
    return (common, DAY, 540 + i, ready, 1005, {"all_signals": side},
            {"all_signals": "fast"} if side else {}, (110, 90), (103, 97), 0)


class TacticsTest(unittest.TestCase):
    def test_selective_trailing_is_frozen_at_signal_time(self):
        for label in ("trail_strong", "trail_weak"):
            for direction in (1, -1, 0):
                s = TacticalStudy(label, False, 20, DAY)
                s.dispatch(frame(0, side=1), True, NONE, direction)
                s.dispatch(frame(1, high=124, low=99, close=123), False, NONE, -direction)
                active = (direction == 1) == (label == "trail_strong")
                self.assertAlmostEqual(s.chain.accounts[0].book.stop, 112.75 if active else 90)

    def test_direction_uses_net_displacement_even_without_breakout(self):
        d = Conditions()
        for i in range(31):
            d.update(frame(i, 98 + i / 10))
        self.assertEqual(d.direction, 1)
        d.update(frame(32, 101))
        self.assertEqual(d.direction, 0)

    def test_reversals_use_prior_range_and_restart_after_gap(self):
        for sign in (1, -1):
            detector = Conditions()
            for i in range(30):
                detector.update(frame(i, 100 + (-1) ** i))
            wick = frame(30, 98.5, 100, 96, 99) if sign == 1 else frame(30, 101.5, 104, 100, 101)
            self.assertEqual(detector.update(wick), (sign, 100, 0))
            self.assertEqual(detector.update(frame(32, 98.5, 100, 96, 99)), NONE)
            self.assertEqual(detector.count, 1)

    def test_resume_needs_first_break_and_eligible_prior_trade(self):
        d = Conditions()
        for i in range(30):
            d.update(frame(i, 96 + i / 5))
        self.assertEqual(d.update(frame(30, 105))[2], 1)
        self.assertEqual(d.update(frame(31, 107))[2], 0)
        s = TacticalStudy("resume", False, 20, DAY)
        s.dispatch(frame(0), True, (0, None, 1))
        a = s.chain.accounts[0]
        self.assertIsNone(a.book.pending)
        s.dispatch(frame(1, side=1), False, NONE)
        s.dispatch(frame(2), False, NONE)
        a.book.stop = 102
        s.dispatch(frame(3, 103, low=101), False, (0, None, 1))
        self.assertIsNone(a.book.pending)
        self.assertFalse(can_resume(a, DAY, frame(4)[0][0], 101, 1))
        self.assertFalse(can_resume(a, "2026-01-06", frame(4)[0][0], 105, 1))
        self.assertFalse(can_resume(a, DAY, frame(4)[0][0], 96, -1))
        s.dispatch(frame(4, 105), False, (0, None, 1))
        self.assertEqual(a.source, "resume")
        s.dispatch(frame(5, 106), False, NONE)
        a.book.stop = 108
        s.dispatch(frame(6, 109, low=107), False, NONE)
        s.dispatch(frame(7, 111), False, (0, None, 1))
        self.assertIsNone(a.book.pending)
        self.assertEqual(a.sources, ["fast", "resume"])

    def test_midpoint_exits_only_at_next_open_in_both_directions(self):
        for direction in (1, -1):
            s = TacticalStudy("fade", False, 20, DAY)
            s.dispatch(frame(0, high=105, low=95), True, (direction, 100 + direction * 2, 0))
            a = s.chain.accounts[0]
            self.assertAlmostEqual(a.book.pending[2], 95 if direction == 1 else 105.2)
            s.dispatch(frame(1, high=104, low=96), False, NONE)
            self.assertFalse(s.chain.exit_next)
            s.dispatch(frame(2, high=104, low=96, close=100 + direction * 3), False, NONE)
            self.assertTrue(s.chain.exit_next)
            self.assertEqual(a.book.side, direction)
            s.dispatch(frame(3, 100 + direction), False, NONE)
            self.assertEqual(a.book.side, 0)
            self.assertAlmostEqual(a.book.trades[0].exit, 100.95 if direction == 1 else 99.25)
            self.assertIn(frame(3)[0][0], s.chain.midpoint_exits)

    def test_trail_uses_ask_for_shorts_and_never_loosens(self):
        for side in (1, -1):
            book = SimpleNamespace(side=side, risk=5, entry=100, stop=100 - 5 * side)
            ask = 0.2 if side < 0 else 0
            tighten(book, 100 + side * 9.9 - ask, 0.2)
            self.assertEqual(book.stop, 100 - 5 * side)
            tighten(book, 100 + side * 13 - ask, 0.2)
            tighten(book, 100 + side * 11 - ask, 0.2)
            self.assertAlmostEqual(book.stop, 100 + 8 * side)

    def test_trail_cannot_close_on_same_bar_and_fade_cannot_change_prior_stop(self):
        s = TacticalStudy("combined", False, 20, DAY)
        s.dispatch(frame(0, side=1), True, NONE)
        s.dispatch(frame(1, high=124, low=99, close=123), False, NONE)
        a = s.chain.accounts[0]
        self.assertAlmostEqual(a.book.stop, 112.75)
        s.dispatch(frame(2, 115), False, (-1, 104, 0))
        self.assertAlmostEqual(a.book.stop, 112.75)
        s.dispatch(frame(3, 111), False, NONE)
        self.assertAlmostEqual(a.book.trades[0].exit, 110.95)
