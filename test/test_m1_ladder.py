import unittest
from datetime import timedelta

import numpy as np

from strategies.m1_execution import costlier, order
from strategies.m1_ladder_test import scan
from strategies.m1_lot_size import SizeBook
from strategies.m1_market import Day, QuoteBlock, parse_start, prefix
from strategies.m1_scale_out import ScaleBook


def sample(moves, side=1):
    start = parse_start("2026-05-11")
    times = np.arange(len(moves))+400
    stamps = [(start+timedelta(minutes=int(t))).isoformat() for t in times]
    c = 400000+side*np.array(moves)
    o = np.r_[c[0], c[:-1]]
    q = QuoteBlock(stamps, o, np.maximum(o, c), np.minimum(o, c), c, np.full_like(c, 20))
    return Day("2026-05-11", q, times, len(c)-1, stamps[-1])


class LadderTest(unittest.TestCase):
    def test_both_directions_and_prefix(self):
        for s in (1, -1):
            d = sample([0, 600, 1200, 1800, 2400, 1550, 1750, 2500, 0, 0], s)
            events = scan(d)
            self.assertEqual([(k, e["rule"], e["direction"]) for k, e in events.items()],
                             [(7, "resume", s), (8, "breakout", s)])
            for k in events:
                self.assertEqual(events[k], scan(prefix(d, k))[k])
            d.times[5:] += 1
            self.assertFalse(scan(d))

    def test_direct_cross_is_excluded(self):
        for s in (1, -1):
            d = sample([0, 600, 1200, 1800, 2400, 1550, 1400, 1000, 0], s)
            self.assertEqual(scan(d)[7]["direction"], -s)
            d.q.close[5] = 400000+1300*s
            self.assertFalse(scan(d))

    def run_position(self, d, s, cls=ScaleBook, need=1000000, extra=0):
        now = parse_start(d.date)
        b = cls(now, 20, extra, log=True)
        b.target = 10000000+need
        self.assertTrue(b.step(d, now, (costlier(order(d, 1, s), extra),), {}))
        self.assertEqual(b.risk.trades, 1)
        return b

    def test_split_same_bar_stop_and_fees(self):
        for s in (1, -1):
            d = sample([0, 2200, -2300, 0], s)
            b = self.run_position(d, s)
            t = b.log[0]
            self.assertEqual(t["reduce_at"], t["exit"])
            self.assertEqual(t["reduce_pnl"], 21400)
            self.assertEqual(t["pnl"], 800)
            self.assertEqual(b.risk.minimum, 10000000-800)
            self.assertEqual(self.run_position(d, s, extra=40).log[0]["pnl"], 0)

    def test_target_precedes_reduction_or_moves_later(self):
        d = sample([0, 2200, 3200, 4000, 5000, 5100])
        early = self.run_position(d, 1, need=40000)
        self.assertNotIn("reduce_at", early.log[0])
        self.assertEqual(early.log[0]["exit"], d.q.stamps[2])
        late = self.run_position(d, 1, need=60000)
        self.assertEqual(late.log[0]["exit"], d.q.stamps[4])
        self.assertEqual(late.log[0]["pnl"], 60800)
        self.assertEqual(self.run_position(d, 1, SizeBook, 60000).log[0]["exit"], d.q.stamps[3])

    def test_no_reduction_when_stop_precedes_close(self):
        d = sample([0, 2500, 3000, 0])
        d.q.low[1] = 397000
        self.assertEqual(self.run_position(d, 1).log, self.run_position(d, 1, SizeBook).log)


if __name__ == "__main__":
    unittest.main()
