import csv
import io
import unittest
from datetime import datetime, timedelta, timezone

from strategies.m1_break_even import RECENT, Retest, simulate


def quote(t, op, high, low, close):
    return (f"2026-11-05T03:{t:02}:00+00:00", op, high, low, close, .2, .3)


class BreakEvenTest(unittest.TestCase):
    def test_separate_bars_and_distinct_references(self):
        w = Retest("origin", ("lost_level", 1, 90, 100))
        self.assertFalse(w.update(quote(1, 104, 110, 97, 98)))
        self.assertEqual(w.anchor, 104.30)
        self.assertEqual(w.update(quote(2, 98, 103, 96, 102)), {"level": ("reclaim", 1, 96)})
        self.assertEqual(w.update(quote(3, 102, 105, 100, 103)), {"cost": ("reject", -1, 110)})
        self.assertFalse(w.update(quote(4, 103, 108, 99, 106)))
        self.assertEqual(w.update(quote(5, 106, 107, 88, 89)), {"stop": ("flush", -1, 107)})
        self.assertFalse(w.active)

    def test_short_chaser_and_stop_recovery(self):
        w = Retest("origin", ("lost_level", -1, 110, 100))
        self.assertFalse(w.update(quote(1, 95, 103, 94, 101)))
        self.assertEqual(w.anchor, 94.70)
        self.assertEqual(w.update(quote(2, 101, 105, 94, 94.5))["cost"], ("reclaim", -1, 105))
        self.assertEqual(w.update(quote(3, 95, 111, 92, 108)), {"stop": ("recover", -1, 111)})

    def test_no_entry_after_failed_open_or_ambiguous_initial_bar(self):
        for op, low in ((100, 96), (104, 89)):
            w = Retest("origin", ("lost_level", 1, 90, 100))
            self.assertFalse(w.update(quote(1, op, 110, low, 99)))
            self.assertFalse(w.active)

    def test_missing_cutoff_uses_first_available_open(self):
        start = datetime(2026, 11, 5, 15, 9, tzinfo=timezone.utc)
        def row(i, op, high, low, close):
            return ((start + timedelta(minutes=i)).isoformat(), op, high, low, close, 1, 20, 0)
        rows = [row(i, 100, 101, 99, 100) for i in range(34)]
        rows += [row(34, 100, 111, 99, 110), row(35, 110, 112, 108, 111),
                 row(40, 112, 114, 91, 93)]
        paths = simulate(rows, csv.writer(io.StringIO()))[RECENT]
        a = paths[0].accounts[-1]
        self.assertEqual(a.gaps, 1)
        self.assertEqual(a.book.trades[0].exit_utc, rows[-1][0])
        self.assertEqual(a.book.trades[0].exit, 111.95)
        self.assertFalse(a.book.side)

    def test_touch_only_vs_crossing(self):
        start = datetime(2026, 11, 5, 9, 0, tzinfo=timezone.utc)
        def row(i, op, high, low, close):
            return ((start + timedelta(minutes=i)).isoformat(), op, high, low, close, 1, 20, 0)
        for low in (99, 98.99):
            rows = [row(i, 100, 101, 99, 100) for i in range(34)]
            rows += [row(34, 100, 111, 99, 110), row(35, 110, 110, 100, 100),
                     row(36, 100, 101, low, 100)]
            paths = simulate(rows, csv.writer(io.StringIO()))[RECENT]
            orders = {p.label: p.accounts[-1].book.pending for p in paths if not p.stress}
            self.assertTrue(orders["stop_recover"])
            self.assertEqual(bool(orders["strict_recover"]), low < 99)
            self.assertEqual(bool(orders["strict_combined"]), low < 99)
