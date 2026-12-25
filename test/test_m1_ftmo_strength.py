import unittest
from datetime import date, datetime, timedelta, timezone

from strategies.m1_ftmo_strength import Strength, order
from strategies.m1_ftmo_weekly import Study


START = datetime(2026, 1, 5, 8, tzinfo=timezone.utc)
DAY = START.date().isoformat()


def frame(i, price=3000, *, side=0, width=2, rejection=0, ready=True, low=None):
    stamp = (START + timedelta(minutes=i)).isoformat()
    high = price + width / 2
    low = price - width / 2 if low is None else low
    common = (stamp, price, high, low, price, 0.2, 0.2, None, False, None)
    return (common, DAY, 540 + i, ready, 1005, {"all_signals": side},
            {"all_signals": "impulse"} if side else {}, (3100, 2990), (high, low), rejection)


class StrengthTest(unittest.TestCase):
    def test_size_requires_aligned_direction_or_wide_prior_range(self):
        for side in (1, -1):
            f = frame(60, side=side)
            self.assertEqual(order("direction", f, (side, False, 0))[-1], 20)
            self.assertEqual(order("direction", f, (-side, True, 0))[-1], 10)
            self.assertEqual(order("range", f, (side, False, 0))[-1], 10)
            self.assertEqual(order("range", f, (0, True, 0))[-1], 20)

    def test_excludes_signal_width_and_restarts_after_missing_minute(self):
        detector = Strength()
        for i in range(60):
            detector.update(frame(i))
        self.assertEqual(detector.update(frame(60, 3010, width=100)), (1, False, 0))
        self.assertTrue(detector.update(frame(61, 3011))[1])
        self.assertEqual(detector.update(frame(63, 2999)), (0, False, 0))
        self.assertEqual(len(detector.widths), 1)

    def test_pullback_is_mirrored_and_not_repeated(self):
        for side in (1, -1):
            d = Strength()
            for i in range(60):
                price = 3000 + side * (0 if i < 54 else 6 - (i - 54) / 2)
                d.update(frame(i, price))
            self.assertEqual(d.update(frame(60, 3000 + 10 * side)), (side, False, side))
            self.assertEqual(d.update(frame(61, 3000 + 15 * side))[2], 0)

    def test_priority_and_deadline(self):
        conditions = (1, True, 1)
        self.assertEqual(order("pullback_range", frame(1), conditions), (1, "pullback", 20))
        self.assertEqual(order("range", frame(1), conditions), (0, None, None))
        self.assertEqual(order("pullback_direction", frame(1, rejection=-1), conditions), (-1, "rejection", 10))
        self.assertEqual(order("pullback_fixed", frame(1, side=1, rejection=-1), conditions), (1, "impulse", 20))
        self.assertEqual(order("pullback_fixed", frame(1, side=1, ready=False), conditions), (0, None, None))

    def test_pending_lot_is_frozen_through_open_and_settlement(self):
        s = Study("direction", True, 20, DAY)
        s.advance(frame(0), 1, "impulse", signal_ounces=10)
        s.advance(frame(1), -1, "trend", signal_ounces=20)
        a = s.chain.accounts[0]
        self.assertEqual((a.ounces, a.commission, a.balance), (10, 1, 99999))
        self.assertEqual(a.book.side, 1)
        s.advance(frame(2, low=2989), 1, "trend", signal_ounces=20)
        self.assertEqual((a.sizes, a.sources, a.balance), ([10], ["impulse"], 99894))
        self.assertEqual((a.ounces, a.commission), (20, 2))
        s.advance(frame(3, low=2989), 0, None)
        self.assertEqual((a.sizes, a.balance), ([10, 20], 99682))
        self.assertEqual(s.origins[date.fromisoformat(DAY)].accounts[0].balance, a.balance)

    def test_target_replacement_does_not_inherit_previous_signal_size(self):
        s = Study("direction", False, 20, DAY)
        s.advance(frame(0), 1, "impulse", signal_ounces=20)
        s.advance(frame(1), 0, None)
        s.advance(frame(2, 3501), 0, None)
        s.advance(frame(3, 3501), 0, None)
        s.advance(frame(4), 1, "impulse", signal_ounces=10)
        self.assertEqual(s.chain.accounts[0].sizes, [20])
        self.assertEqual(s.chain.accounts[1].ounces, 10)
        self.assertEqual(len(s.origins[date.fromisoformat(DAY)].accounts), 1)
