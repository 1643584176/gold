import unittest
from datetime import datetime, timedelta, timezone

from strategies.m1_ftmo_position import History, Positions, choices, describe, location, outcome
from strategies.m1_ftmo_position_summary import disjoint_events, summarize


START = datetime(2026, 1, 5, 8, tzinfo=timezone.utc)


def update(p, i, signal=None, close=100, cutoff=1005):
    now = START + timedelta(minutes=i)
    common = (now.isoformat(), 100, max(close, 101), min(close, 99), close, 0.2, 0.2)
    return p.update(now, now.date().isoformat(), 540 + i, cutoff, common, 120, signal, True)


class PositionTest(unittest.TestCase):
    def test_both_sides_and_failed_breakouts(self):
        self.assertEqual(location(106, 103, 105.5, 105, 95), "break_high")
        self.assertEqual(location(97, 94, 94.5, 105, 95), "break_low")
        self.assertEqual(location(106, 100, 104, 105, 95), "failed_high")
        self.assertEqual(location(100, 94, 95, 105, 95), "failed_low")
        self.assertEqual(location(106, 94, 100, 105, 95), "both_edges")

    def test_preceding_window_does_not_include_current_bar(self):
        h = [("", 100, 2, 100)] * 45 + [("", 100, 1, 100)] * 15
        f = describe(h, 101, 99, 107, 100, 106, 350)
        self.assertEqual(f[:4], ("break_high", 1, 1, 1))
        self.assertEqual(f[6:9], (1.75, 0.5, 1.5))
        self.assertEqual(choices(1, "fast", f, (2, 40, 9, 10, 11, 10), 106, 107, 100),
                         (True, True, True, False))

    def test_outcome_distinguishes_direction_from_whipsaw(self):
        for d, label in ((1, "up"), (-1, "down")):
            self.assertEqual(outcome(100, 1, [(100 + d * i,) * 3 for i in range(1, 16)])[0], label)
        self.assertEqual(outcome(100, 1, [(101, 99, 100)] * 15)[0], "quiet")
        self.assertEqual(outcome(100, 1, [(104, 96, 100)] * 15)[0], "volatile")

    def test_current_day_hidden_then_oldest_day_expires(self):
        h = History()
        key = ("upper", 1, 1, 0)
        for _ in range(40):
            h.observe(key, "up")
        self.assertEqual(h.match(key)[1], 0)
        h.finish_day()
        self.assertEqual(h.match(key), (4, 40, 40, 0, 0, 0))
        self.assertEqual(h.match(("upper", 1, 1, 1))[0], 3)
        for _ in range(120):
            h.observe(key, "down")
            h.finish_day()
        self.assertEqual(h.match(key), (4, 120, 0, 120, 0, 0))

    def test_signal_frozen_before_observation_and_exact_horizon(self):
        p = Positions()
        for i in range(60):
            update(p, i)
        update(p, 60, (1, "fast"), 105)
        original = p.diagnostics[0]
        self.assertEqual(original[4], "break_high")
        self.assertEqual(original[8:10], (101, 99))
        for i in range(61, 75):
            update(p, i, close=106)
        self.assertFalse(p.results)
        update(p, 75, close=112)
        self.assertEqual(p.diagnostics[0], original)
        self.assertEqual(p.results[0][2:4], ("up", 7))
        self.assertEqual(p.results[0][4:], (7, -6))

    def test_gap_or_cutoff_excludes_outcome_without_erasing_decision(self):
        for gap in (True, False):
            p = Positions()
            for i in range(60):
                update(p, i)
            update(p, 60, (-1, "trend"), 90)
            for i in range(62 if gap else 61, 77):
                update(p, i, cutoff=615)
            self.assertFalse(p.results)
            self.assertEqual(len(p.diagnostics), 1)

    def test_nonoverlap_is_chosen_before_seeing_outcome(self):
        stamps = [(START + timedelta(minutes=i)).isoformat() for i in (0, 1, 15)]
        signals = [dict(signal_utc=t, location="lower", side="-1", samples="0") for t in stamps]
        outcomes = {stamps[1]: dict(outcome="up"), stamps[2]: dict(outcome="down")}
        events = list(disjoint_events(signals, outcomes))
        self.assertEqual([e["signal_utc"] for e in events], stamps[2:])
        self.assertEqual(next(summarize(events))[7:9], (1, 0))
