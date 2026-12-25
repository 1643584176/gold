import csv
import io
import unittest
from datetime import datetime, timedelta, timezone

from strategies.m1_follow_through import FollowThrough, RULES, START, Study, classify, simulate
from strategies.m1_pressure import PressureReplay
from strategies.m1_spike_response import RECENT


class FollowTest(unittest.TestCase):
    def test_record_closes_require_separate_progress(self):
        self.assertEqual(classify([100, 100, 105]), "one")
        self.assertEqual(classify([100, 101, 100, 101]), "one")
        self.assertEqual(classify([100, 102, 102, 103]), "steady")
        self.assertEqual(classify([100, 102, 101, 103]), "recovered")
        self.assertEqual(classify([-110, -108, -109, -107]), "recovered")

    def test_only_prices_since_second_pivot_and_no_future_labels(self):
        lead = [(110, 105, 107), (107, 103, 104), (104, 100, 101),
                (106, 104, 105), (105, 102, 103)]
        for d in (1, -1):
            for extra, kind in [([], "one"), ([(105, 103, 104)], "steady"),
                                ([(105, 103, 104), (104, 103, 103)], "recovered")]:
                trace = io.StringIO()
                detector = FollowThrough(3, csv.writer(trace))
                for t, (h, l, c) in enumerate(lead + extra + [(107, 104, 107)]):
                    if d < 0:
                        h, l, c = 210 - l, 210 - h, 210 - c
                    r = detector.update(str(t), h, l, c, {}, 110, 100)
                self.assertEqual(r[kind], r["skip_near"])
                self.assertEqual("repeat" in r, kind != "one")
                self.assertEqual(r[kind][1], d)
                trace_row = next(csv.reader(io.StringIO(trace.getvalue())))
                self.assertEqual(trace_row[4:6], ["4", kind])
                self.assertEqual(trace_row[6], "0")
                self.assertEqual(len(trace_row[7].split()), len(extra) + 2)
                self.assertEqual("context" in r, kind != "one")

    def test_last_spike_must_be_earlier_and_in_the_same_direction(self):
        for prior in (1, -1):
            detector = FollowThrough(3)
            for i in range(3):
                detector.update(str(i), 102, 98, 100, {}, 102, 98)
            moves = {"new_extreme": ("new_extreme", prior, 98 if prior > 0 else 102)}
            h, l, c = (110, 103, 109) if prior > 0 else (100, 92, 93)
            detector.update("spike", h, l, c, moves, 102, 98)
            for i, (h, l, c) in enumerate([(111, 104, 110), (107, 103, 104), (104, 100, 101),
                                           (106, 104, 105), (105, 102, 103), (107, 104, 107)]):
                signals = detector.update(str(i), h, l, c, {}, 111, 92)
            self.assertIn("one", signals)
            self.assertEqual("context" in signals, prior == 1)
            self.assertEqual(FollowThrough().last_spike, 0)

    def test_keeps_normal_breakouts(self):
        d = FollowThrough()
        normal = ("new_extreme", 1, 90)
        orders = d.update("t", 106, 102, 105, {"new_extreme": normal}, 103, 95)
        self.assertTrue(all(orders[name] == normal for name in RULES))

    def test_replay_and_independent_windows(self):
        start = datetime(2026, 11, 5, 10, tzinfo=timezone.utc)
        def row(i, op, high, low, close):
            return ((start + timedelta(minutes=i)).isoformat(), op, high, low, close, 1, 20, 0)
        bars = [row(i, 100, 101, 99, 100) for i in range(34)]
        bars += [row(34, 100, 111, 100, 110), row(35, 110, 113, 109, 112),
                 row(36, 112, 113, 98, 100), row(20160, 100, 101, 99, 100)]
        runs = simulate(bars, (START, RECENT), rules=("repeat",), detector=FollowThrough, replay=Study)
        ordinary = simulate(bars, (START,), rules=("repeat",), detector=FollowThrough, replay=PressureReplay)
        for p, ref in zip(runs[START], ordinary[START]):
            self.assertEqual(p.net, ref.net)
            self.assertEqual(p.excluded.net, ref.net)
            self.assertEqual(p.accounts[0].book.trades, ref.accounts[0].book.trades)
            window = next(r for r in p.windows.results if r[:2] == ("2026-11-05", 14))
            self.assertEqual(window[5], p.net)
