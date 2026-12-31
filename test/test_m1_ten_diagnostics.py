import unittest
from itertools import product

import numpy as np

from strategies.m1_departure_check import departure, pairs
from strategies.m1_fill_diagnostic import best_exit, prefixes, sustained
from strategies.m1_market import Day, QuoteBlock
from strategies.m1_sustained_exit import signal, verify


def previous(values):
    q = np.array(values)
    return Day("sample", QuoteBlock(list(map(str, range(len(q)))), q, q, q, q, q),
               np.arange(len(q)), len(q), "")


class DiagnosticTest(unittest.TestCase):
    def test_first_profit_interval_is_fixed_not_rolling(self):
        moves = np.array([100]+[110]*15+[200]*16+[110, 109])
        expected = (15, 110, len(moves)-1)
        self.assertEqual(signal(np.arange(len(moves)), moves, 100), expected)
        self.assertIsNone(signal(np.arange(len(moves)-1), moves[:-1], 100))
        for side in (-1, 1):
            day = previous(5000+side*moves-(20 if side < 0 else 0))
            day = day._replace(q=day.q._replace(spread=np.full(len(moves), 20)))
            self.assertEqual(verify(day, 0, side, 5000, 100), expected)

    def test_gap_resets_confirmation_and_does_not_remove_an_existing_reference(self):
        moves = np.array([101]*15+[99])
        t = np.arange(16)
        t[15] += 2
        self.assertEqual(signal(t, moves, 100), (14, 101, 15))
        t[3:] += 2
        self.assertIsNone(signal(t, moves, 100))

    def test_last_departure_and_gap(self):
        for sign in (-1, 1):
            day = previous([sign*x for x in (-1, 1, -1, 1, 3, 2)])
            item = departure(day, 0, 3)
            self.assertEqual((item["count"], item["sign"], item["group"]), (3, sign, "gave_back"))
            self.assertEqual(departure(day, 0, 2)["group"], "away")
            self.assertEqual(departure(day, 0, 4)["group"], "near")
            day.times[-1] += 1
            self.assertEqual(departure(day, 0, 2)["group"], "gap_after")
        self.assertEqual(departure(previous([-1, 0, 1]), 0, 1)["group"], "touch")
        self.assertEqual(departure(previous([-1, 1, 0, 2]), 0, 1)["group"], "touch_after")

    def test_matching_keeps_context_and_does_not_use_pnl(self):
        def record(d, group, count=2):
            return dict(stamp=f"2025-01-{d:02}T01:01", group=group, side=1, sign=-1, count=count,
                        step=50, trend=dict(net=0), fade=dict(net=d*100), first=True)
        rows = [record(1, "away"), record(1, "near"), record(2, "near", 1),
                record(3, "near"), record(4, "away")]
        self.assertEqual(pairs(rows)["matches"], [(3, 0), (1, 4)])
        rows[3]["fade"]["net"] = -10000
        self.assertEqual(pairs(rows)["matches"], [(3, 0), (1, 4)])

    def test_best_open_respects_stop_and_next_entry(self):
        for side in (-1, 1):
            path = 10000+side*np.array([0, 0, 120, 230, 450])
            trade = (1, side, 10000, 10000-side*50, 3, 10000-side*50, path)
            self.assertEqual(best_exit(trade, 2), (1800, 2))
            self.assertEqual(best_exit(trade, 4), (4000, 3))
            self.assertEqual(sustained(trade, 4, np.arange(5), 2), (1800, 2))
            self.assertIsNone(sustained(trade, 4, np.array([0, 1, 2, 4, 5]), 2))

    def test_any_prefix_can_finish_early(self):
        pnl = [300000, 450000, -900000, 740000, -800000]
        gain = [160000, 150000, 900000, 300000, 100000]
        brute = []
        for changes in product((0, 1), repeat=len(gain)):
            total = 0
            for i, change in enumerate(changes):
                total += pnl[i]+change*gain[i]
                brute.append((sum(changes[:i+1]), total))
        result = prefixes(pnl, gain)
        self.assertEqual(result["one"], max(p for n, p in brute if n <= 1))
        self.assertEqual(result["best"], max(p for n, p in brute))
        self.assertEqual(result["changes"], min(n for n, p in brute if p >= 1000000))
