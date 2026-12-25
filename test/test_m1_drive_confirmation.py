import unittest
from datetime import datetime, timedelta, timezone

from strategies.m1_drive_confirmation import Detector, RULES, simulate
from strategies.m1_drive_retest import Retest
from strategies.m1_pressure import PressureReplay
from strategies.m1_spike_response import RECENT


class ConfirmationTest(unittest.TestCase):
    def test_decision_then_separate_close_in_either_direction(self):
        for side in (1, -1):
            for route, first in (("resume", 1050), ("reject", 950)):
                for direction in (1, -1):
                    d = Detector()
                    d.watch = Retest("origin", side, side * 1000, 10)

                    def feed(high, low, close):
                        if side < 0:
                            high, low = -low, -high
                        return d.update(str(len(d.bars)), high/100, low/100, side*close/100,
                                        {}, 20, -20)

                    feed(1040, 960, 1000)
                    orders = feed(1060, 940, first)
                    self.assertIn(route + "_only", orders)
                    self.assertNotIn("extend", orders)
                    self.assertNotIn("flip", orders)
                    # Both wicks cross. The close only ties the decision high.
                    self.assertFalse(feed(1100, 900, 1060).get("extend"))
                    event = feed(1070, 930, 1000 + direction*70)
                    kind = "extend" if (first - 1000)*direction > 0 else "flip"
                    self.assertEqual(event[kind], event[route + "_" + kind])
                    self.assertEqual(event[kind][1:], (side*direction, side*(9 if direction > 0 else 11)))
                    self.assertNotIn(kind + "_buffer", event)
                    later = feed(1080, 920, 1000 + direction*80)
                    self.assertIn(kind + "_buffer", later)
                    self.assertNotIn(kind, later)
                    self.assertFalse(d.pending_tests)

    def test_new_drive_cancels_both_watches(self):
        d = Detector()
        d.watch = Retest("origin", 1, 1000, 10)
        d.update("test", 11, 9, 10, {}, 20, 5)
        d.update("first", 12, 10, 12, {}, 20, 5)
        self.assertEqual(len(d.pending_tests), 2)
        orders = d.update("new", 14, 12, 14, {"drive": ("drive", 1, 10)}, 20, 5)
        self.assertFalse(d.pending_tests)
        self.assertNotIn("extend", orders)

    def test_signal_prefix_next_open_and_gap(self):
        start = datetime(2026, 11, 5, 10, tzinfo=timezone.utc)

        def row(i, h, l, c):
            return ((start + timedelta(minutes=i)).isoformat(), c, h, l, c, 1, 20, 0)

        def book(rows):
            paths = simulate(rows, (RECENT,), rules=RULES, detector=Detector, replay=PressureReplay)
            return next(p.accounts[0].book for p in paths[RECENT] if p.label == "extend" and not p.stress)

        bars = [row(0, 120, 115, 118)] + [row(i, 104, 99, 100) for i in range(1, 31)]
        bars += [row(i, 103, 100, 103) for i in range(31, 34)]
        bars += [row(34, 105, 101, 105), row(35, 108, 104, 108),
                 row(36, 107, 103, 103), row(37, 109, 104, 108)]
        self.assertFalse(book(bars).pending)
        self.assertFalse(book(bars + [row(39, 111, 106, 110)]).pending)
        bars.append(row(38, 111, 106, 110))
        self.assertEqual(book(bars).pending, (bars[-1][0], 1, 103))
        self.assertEqual(book(bars + [row(39, 112, 108, 111)]).entry, 111.25)
        self.assertFalse(book(bars + [row(40, 112, 108, 111)]).side)
