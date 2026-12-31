import unittest
from collections import Counter

import numpy as np

from strategies.m1_execution import cut, net, order
from strategies.m1_macd_platform import Bars, FRAMES, Signals, align, cross, read_bars
from strategies.m1_market import ROOT, get_day, quote_index


def through(frames, stamp):
    return [Bars(*(v[:b.end.searchsorted(stamp, side="right")] for v in b)) for b in frames]


class PlatformTest(unittest.TestCase):
    def test_alignment_includes_only_closed_bars(self):
        b = Bars(np.array([60, 120]), None, None, None)
        np.testing.assert_array_equal(align(b, np.array([1, -1]), [45, 60, 115, 120]), [0, 1, 1, -1])
        np.testing.assert_array_equal(cross(np.array([0, 1, 2, -1, -2, 0, 1])), [0, 1, 0, -1, 0, 0, 1])

    def test_exit_time_never_backdates_a_second_failure(self):
        obj = Signals.__new__(Signals)
        obj.five = Bars(np.arange(5, 31, 5), None, None, np.array([10, 9, 10, 9, 7, 10]))
        obj.bottom = np.full(6, 8)
        obj.kd = np.array([0, -1, 0, 0, 0, 0])
        self.assertEqual(obj.exits(1, 5, 35), dict(kd=10, platform=25, either=10, both=25))
        obj.kd = np.array([0, 0, 0, 0, -1, 0])
        self.assertEqual(obj.exits(1, 5, 35)["both"], 35)

    def test_double_trigger_only_enters_once(self):
        obj = Signals.__new__(Signals)
        one = np.array([1])
        obj.trend = obj.momentum = [one, one]
        obj.fan = obj.dayfan = obj.cross = obj.box = obj.hist = obj.standard = one
        labels = [m for m, side in obj.entries(0)]
        for m in ("full", "patient", "fan_cross", "fan_break", "daily"):
            self.assertEqual(labels.count(m), 1)
        obj.trend = [one, -one]
        self.assertEqual(set(dict(obj.entries(0))), {"raw", "standard", "no_htf", "htf_macd"})

    def test_real_prefix_signals_and_execution(self):
        frames = [read_bars(*p) for p in FRAMES]
        s = Signals(frames)
        index = quote_index(cache=ROOT/"macd_index.json")
        for year in (2020, 2023, 2026):
            first = s.bar.end.searchsorted(np.datetime64(f"{year}-01-01", "m").astype(int))
            for i in range(first, len(s.bar.end)):
                stamp = int(s.bar.end[i])
                if not 360 <= stamp % 1440 < 1100 or "full" not in dict(s.entries(i)):
                    continue
                day = get_day(str(np.datetime64(stamp, "m"))[:10], index)
                paths, guards = s.plans(day, Counter())
                if not guards["full"] or day.times[guards["full"][0][0]] != stamp % 1440:
                    continue
                short = Signals(through(frames, stamp))
                self.assertEqual(list(short.entries(-1)), list(s.entries(i)))
                self.assertEqual(s.box[i], int(s.bar.close[i] > max(s.bar.high[i-21:i]))-
                                 int(s.bar.close[i] < min(s.bar.low[i-21:i])))
                for seq in paths.values():
                    self.assertTrue(all(a[4] < b[0] for a, b in zip(seq, seq[1:])))
                    for tr in seq:
                        rebuilt = order(day, *tr[:2])
                        self.assertLessEqual(tr[4], rebuilt[4])
                        if tr[4] < rebuilt[4] or net(tr) != net(rebuilt):
                            rebuilt = cut(rebuilt, tr[4])
                        self.assertEqual(rebuilt[:6], tr[:6])
                break
            else:
                self.fail(f"No regular entry for {year}")
