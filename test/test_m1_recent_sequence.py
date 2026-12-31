import unittest
from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from strategies.m1_market import Day, QuoteBlock
from strategies.m1_recent_quotes import load_cache, save_cache
from strategies.m1_recent_round import boundary, observe, verify
from strategies.m1_recent_sequence import analyze, combine, inside


def session():
    bid = np.array([5000, 10100, 10500, 10000, 10300, 10200, 10800])
    stamps = [f"2025-01-07T00:0{i}:00+00:00" for i in range(len(bid))]
    q = QuoteBlock(stamps, bid, bid+10, bid-10, bid, np.arange(20, 41, 3))
    return Day("2025-01-07", q, np.arange(len(bid)), 6, stamps[-1])


def exhaustive(day, sides, separate, starts, ends):
    best = [0]*(len(sides)+1)
    q = day.q

    def visit(n, first, cost, net):
        if n == len(sides):
            for b in range(cost, len(best)):
                best[b] = max(best[b], net)
            return
        visit(n+1, first, cost, net)
        for i in range(max(first, starts[n]+1), ends[n]):
            for j in range(i+1, ends[n]+1):
                for side in (-1, 1):
                    fee = 40+q.spread[i-1 if side > 0 else j-1]
                    gain = (side*(q.op[j]-q.op[i])-fee)*20
                    visit(n+1, j+int(separate), cost+int(side != sides[n]), net+gain)
    visit(0, 1, 0, 0)
    return best


class SequenceTest(unittest.TestCase):
    def test_every_side_sequence_matches_all_admissible_fills(self):
        d = session()
        for sides in product((-1, 1), repeat=3):
            for separate in (False, True):
                for starts in ([0, 0, 0], [0, 2, 4]):
                    rows = analyze(d, sides, separate, starts)
                    self.assertEqual([r["net"] for r in rows],
                                     exhaustive(d, sides, separate, starts, [6]*3))
                    for b, row in enumerate(rows):
                        slots = [t["slot"] for t in row["trades"]]
                        self.assertEqual(slots, sorted(set(slots)))
                        self.assertLessEqual(sum(t["side"] != sides[t["slot"]]
                                                 for t in row["trades"]), b)

    def test_fixed_lifetimes_include_single_bar_stops(self):
        d = session()
        sides, spans = [1, -1, -1], [(1, 2), (3, 3), (4, 6)]
        trades = [dict(entry=d.q.stamps[i], exit=d.q.stamps[j], side=s)
                  for (i, j), s in zip(spans, sides, strict=True)]
        self.assertEqual([v["net"] for v in inside(d, trades)],
                         exhaustive(d, sides, True, [0, 2, 3], [2, 3, 6]))

    def test_changes_are_counted_across_days(self):
        result = combine([[20, 35], [30, 60, 65]], target=90)
        self.assertEqual(result["curve"], [50, 80, 95, 100])
        self.assertEqual(result["needed"], 2)
        self.assertEqual(result["plan"], [1, 1])

    def test_cache_rejects_stale_keys_and_broken_files(self):
        day = session()
        with TemporaryDirectory(dir=Path(__file__).parent) as tmp:
            path = Path(tmp)/"test.npz"
            save_cache(path, "key", {day.date: day})
            copy = load_cache(path, "key", [day.date])[day.date]
            self.assertEqual(copy.q.stamps, day.q.stamps)
            np.testing.assert_array_equal(copy.q.spread, day.q.spread)
            self.assertIsNone(load_cache(path, "different", [day.date]))
            self.assertIsNone(load_cache(path, "key", ["2026-01-01"]))
            path.write_bytes(b"bad")
            self.assertIsNone(load_cache(path, "key", [day.date]))


class RoundTest(unittest.TestCase):
    def test_round_level_is_strict_and_mirrored(self):
        self.assertEqual(boundary(330000, -1, 0), 320000)
        self.assertEqual(boundary(330000, 1, 0), 340000)
        self.assertEqual(boundary(330001, -1, 0), 330000)
        self.assertEqual(boundary(330001, 1, 5000), 335000)

    def test_cost_exit_cancelled_by_fresh_extreme(self):
        for side in (-1, 1):
            day = session()
            close = day.q.close
            close[:] = 330000+side*np.array([-1000, 20, 150, -10, 100, -1100, -1200])
            entry = 330000-side*1000
            hit = observe(day, 1, side, entry, 0)
            self.assertEqual(hit, (330000, 1, 3, 330000+side*150, 5))
            self.assertEqual(verify(day, 1, side, entry, 0, False), 3)
            self.assertEqual(verify(day, 1, side, entry, 0, True), 5)
            close[4] = 330000+side*151
            self.assertIsNone(observe(day, 1, side, entry, 0)[-1])
            self.assertIsNone(verify(day, 1, side, entry, 0, True))
