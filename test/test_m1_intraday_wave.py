import unittest

import numpy as np

from strategies.m1_execution import order
from strategies.m1_intraday_rise import schedule, support
from strategies.m1_intraday_wave import band, history_row, plans, scan, trailing
from strategies.m1_market import Day, QuoteBlock, prefix


def day_with(values, start=60, n=400):
    t = start+np.arange(n)
    date = "2026-01-12"
    stamps = [f"{date}T{j//60:02d}:{j%60:02d}:00+00:00" for j in t]
    prices = np.full(n, 320000)
    prices[:len(values)] += values
    q = QuoteBlock(stamps, prices.copy(), prices+20, prices-20, prices.copy(), np.full(n, 20))
    return Day(date, q, t, n-1, stamps[-1])


class SessionWaveTest(unittest.TestCase):
    def test_history_by_elapsed_clock_excludes_gaps_and_cutoff(self):
        day = day_with([0, 100, 200], n=4)
        day.times[2:] += 1
        x = history_row(day)
        self.assertEqual(x[3], 100/320000)
        self.assertTrue(np.isnan(x[2]) and np.isnan(x[4]))
        h = np.array([[float(i), np.nan if i == 1 else i] for i in range(5)])
        self.assertEqual(band(h)[0], 3.)
        self.assertTrue(np.isnan(band(h)[1]))

    def test_scan_uses_only_history_at_each_fill(self):
        d = day_with([0, 1000, 1700, 1200, 1800, 1800], start=0, n=8)
        curve = np.zeros(1440)
        events = scan(d, curve)
        self.assertEqual(events[:4], [(1, "opening", 1), (2, "expand", 1),
                                      (4, "turn", -1), (5, "resume", 1)])
        for k, mode, s in events:
            self.assertEqual(scan(prefix(d, k), curve)[-1], (k, mode, s))
        d.times[2:] += 1
        self.assertNotIn((2, "expand", 1), scan(d, curve))

    def test_next_open_for_retracement_and_intrabar_stop_priority(self):
        d = day_with([0, 1300, 1200, 400, 500])
        t = trailing(d, 1, 1)
        self.assertEqual((t[4], t[5]), (4, 320500))
        d.q.low[3] = 318000
        t = trailing(d, 1, 1)
        self.assertEqual((t[4], t[5]), (3, t[3]))

    def test_no_fill_after_gap_no_overlap_and_empty_guard(self):
        d = day_with([0]*8)
        e = [(1, "expand", 1), (5, "expand", -1)]
        self.assertEqual(len(plans(d, e, "expand")), 1)
        self.assertEqual(plans(d, e, "expand", True), ())
        d.times[1:] += 1
        self.assertIsNone(plans(d, e, "expand"))

    def test_rebuild_releases_slots_and_regular_guard_uses_own_signal(self):
        d = day_with([0]*8)
        e = [(1, "expand", -1), (5, "expand", 1), (330, "expand", 1)]
        base = (order(d, 310, -1),)
        self.assertEqual(schedule(d, e, base, "rise")[0][0], 5)
        self.assertEqual(schedule(d, e, base, "rise", True)[0][0], 330)
        self.assertEqual(schedule(d, e, base, "pulse", True)[0][0], 310)
        self.assertEqual(schedule(d, [], base, "rise"), ())
        self.assertEqual([t[0] for t in schedule(d, e, base, "pulse")], [5])

    def test_early_position_does_not_displace_regular_trade(self):
        d = day_with([0]*8)
        base = (order(d, 310, -1),)
        position, regular = support(d, [(2, "expand", 1)], base)
        self.assertEqual(d.times[position[4]], 345)
        self.assertEqual(regular[:6], base[0][:6])
