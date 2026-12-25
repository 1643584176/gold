import csv
import io
import unittest
from datetime import datetime, timedelta, timezone

from strategies.m1_level_audit import audit
from strategies.m1_local_levels import LocalLevels, Peaks, RULES, Study, simulate
from strategies.m1_pressure import PressureReplay
from strategies.m1_spike_response import RECENT


PULLBACK = [(110, 105, 107), (107, 103, 104), (104, 100, 101),
            (106, 104, 105), (105, 102, 103), (105, 103, 104), (107, 104, 107)]


def feed(bars, side=1):
    trace = io.StringIO()
    detector = LocalLevels(3, csv.writer(trace))
    results = []
    for i, (h, l, c) in enumerate(bars):
        if side < 0:
            h, l, c = 210 - l, 210 - h, 210 - c
        results.append(detector.update(str(i), h, l, c, {}, 120, 90))
    return results, list(csv.reader(io.StringIO(trace.getvalue())))


class LocalLevelTest(unittest.TestCase):
    def test_confirmation_and_invalidation(self):
        peaks = Peaks(1)
        for i, (price, expected) in enumerate([(100, []), (105, []), (105, []), (104, []),
                                              (110, []), (109, [4]), (111, [])]):
            peaks.update(i, price, price - 2, price - 1, True, 6)
            self.assertEqual([j for j, _ in peaks.active], expected)

    def test_same_setup_with_different_observed_histories(self):
        for d in (1, -1):
            short_history = [(108, 104, 106), *PULLBACK]
            signals, trace = feed(short_history, d)
            self.assertFalse(any("local" in r for r in signals[:-1]))
            orders = signals[-1]
            self.assertEqual(orders["local"], orders["repeat"])
            self.assertEqual(orders["agree"], orders["repeat"])
            self.assertNotIn("inside_only", orders)
            self.assertEqual(trace[0][2:4], ["1", "2"])
            longer, trace = feed([(120, 108, 112), *short_history], d)
            last = longer[-1]
            self.assertEqual(last["inside_only"], orders["local"])
            self.assertEqual(last["combined"], orders["local"])
            self.assertNotIn("repeat", last)
            self.assertNotIn("agree", last)
            self.assertEqual(trace[0][6], "6")

    def test_missing_left_neighbour_and_one_push_do_not_qualify(self):
        orders, _ = feed(PULLBACK)
        self.assertIn("repeat", orders[-1])
        self.assertNotIn("local", orders[-1])
        first, _ = feed([(108, 104, 106), *PULLBACK[:5], PULLBACK[-1]])
        self.assertNotIn("local", first[-1])

    def test_prefix_ends_pending_next_open_only_and_gap_cancels(self):
        start = datetime(2026, 11, 5, 10, tzinfo=timezone.utc)
        def row(i, h, l, c, op=None):
            return ((start + timedelta(minutes=i)).isoformat(), c if op is None else op, h, l, c, 1, 20, 0)
        prefix = [row(i, 108, 104, 106) for i in range(30)]
        prefix += [row(i, *v) for i, v in enumerate(PULLBACK, 30)]
        def book(bars, replay):
            paths = simulate(bars, (RECENT,), rules=("agree",), detector=LocalLevels, replay=replay)
            return paths[RECENT][0].accounts[0].book
        for replay in (Study, PressureReplay):
            pending = book(prefix, replay)
            self.assertTrue(pending.pending)
            self.assertFalse(pending.side)
            for i, op, expected in ((37, 107, 1), (37, 109.8, 0), (38, 107, 0)):
                b = book(prefix + [row(i, 112, 105, 110, op)], replay)
                self.assertEqual(b.side, expected)
                if expected:
                    self.assertEqual(b.entry, 107.25)

    def test_ordinary_breakout_has_priority(self):
        order = ("new_extreme", 1, 98)
        signals = LocalLevels().update("0", 110, 100, 109, {"new_extreme": order}, 100, 90)
        for name in RULES:
            if name != "inside_only":
                self.assertEqual(signals[name], order)
        self.assertNotIn("inside_only", signals)

    def test_audit_uses_only_the_prefix_and_distinguishes_short_history(self):
        start = datetime(2026, 11, 5, 10, tzinfo=timezone.utc)
        bars = [(120, 108, 112)] + [(108, 104, 106)] * 122 + PULLBACK
        rows = [((start + timedelta(minutes=i)).isoformat(), c, h, l, c, 1, 20, 0)
                for i, (h, l, c) in enumerate(bars + [(115, 90, 95)])]
        trade = dict(rule="inside_only", signal_utc=rows[-2][0], side="long", cost="normal",
                     initial_stop="102", source="early@110.00", net_usd="-120")
        result = list(audit({"2026-11-05": rows}, [trade]))
        self.assertEqual(result[0][5:8], (True, "early@110.00", ""))
