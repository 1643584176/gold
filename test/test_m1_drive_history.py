import unittest
from datetime import datetime, timedelta, timezone

from strategies.m1_drive_history import history
from strategies.m1_drive_retest import Response, Retest, RULES, simulate
from strategies.m1_pressure import PressureReplay
from strategies.m1_spike_response import RECENT


class DriveTest(unittest.TestCase):
    def test_history_is_mirrored_and_separates_visits_from_ticks(self):
        for side in (1, -1):
            def classify(prior):
                bars = prior + [(960, 900, 940)] * 29 + [(1000, 940, 960)]
                return history([(str(i), l if side > 0 else -h, h if side > 0 else -l, side*c)
                                for i, (h, l, c) in enumerate(bars)], side, 10)
            self.assertEqual(classify([]).name, "single")
            tested = classify([(1005, 980, 995), (1015, 950, 1010)])
            self.assertEqual((tested.name, tested.visits), ("tested", 2))
            returned = classify([(1120, 1030, 1100), (1015, 960, 990)])
            self.assertEqual((returned.name, returned.level, returned.width), ("return", side*1000, 100))
            self.assertEqual((returned.beyond, returned.back, returned.excursion), ("0", "2", 100))

    def test_retest_requires_a_later_close_outside_both_edges(self):
        for side in (1, -1):
            for test_close, final, kind in [(1020, 1100, "held"), (985, 1100, "regained"),
                                           (1000, 1100, "regained"), (1020, 945, "reject")]:
                w = Retest("drive", side, side * 1000, 10)
                def feed(stamp, high, low, close):
                    if side < 0:
                        high, low, close = -low, -high, -close
                    return w.update(stamp, high, low, close)
                self.assertIsNone(feed("before", 1050, 1020, 1030))
                self.assertIsNone(feed("test", 1040, 980, test_close))
                self.assertIsNone(feed("tie", 1060, 960, 1040))
                event, order = feed("decision", 1110, 940, final)
                self.assertEqual(event, kind)
                self.assertEqual(order[1], -side if kind == "reject" else side)
                self.assertEqual(order[2], side * (11.1 if kind == "reject" else 9.4))
                self.assertIsNone(feed("repeat", 1130, 940, 1120))

    def test_gap_across_band_and_new_drive_cancel(self):
        w = Retest("drive", 1, 1000, 10)
        self.assertIsNone(w.update("gap", 989, 960, 975))
        self.assertTrue(w.done)
        d = Response()
        d.watch = Retest("old", 1, 1000, 10)
        d.update("new", 11, 9, 10, {"drive": ("drive", 1, 9)}, 12, 8)
        self.assertIsNone(d.watch)

    def test_confirmed_reclaim_orders_next_minute_only(self):
        start = datetime(2026, 11, 5, 10, tzinfo=timezone.utc)
        def row(i, h, l, c):
            return ((start + timedelta(minutes=i)).isoformat(), c, h, l, c, 1, 20, 0)
        bars = [row(0, 120, 115, 118)] + [row(i, 104, 99, 100) for i in range(1, 31)]
        bars += [row(i, 103, 100, 103) for i in range(31, 34)]
        bars += [row(34, 105, 101, 105), row(35, 108, 104, 108),
                 row(36, 107, 103, 103), row(37, 109, 104, 108)]
        def replay(rows):
            paths = simulate(rows, (RECENT,), rules=RULES, detector=Response, replay=PressureReplay)
            return {p.label: p.accounts[0].book for p in paths[RECENT] if not p.stress}
        self.assertTrue(replay(bars[:36])["return"].pending)
        self.assertFalse(replay(bars[:37])["regained"].pending)
        books = replay(bars)
        self.assertEqual(books["regained"].pending, (bars[-1][0], 1, 103))
        self.assertEqual(books["regained"].pending, books["lost_band"].pending)
        self.assertFalse(books["inside_band"].pending)
        on_edge = replay(bars[:36] + [row(36, 107, 103, 103.70), bars[-1]])
        self.assertTrue(on_edge["inside_band"].pending)
        self.assertFalse(on_edge["lost_band"].pending)
        self.assertFalse(books["regained"].side)
        self.assertFalse(books["held"].pending)
        self.assertEqual(replay(bars + [row(38, 110, 104, 109)])["regained"].entry, 109.25)
        self.assertFalse(replay(bars + [row(39, 110, 104, 109)])["regained"].side)
