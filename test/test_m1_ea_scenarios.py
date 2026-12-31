import unittest
from datetime import timedelta

import numpy as np

from strategies.m1_account_risk import INITIAL
from strategies.m1_ea_reconcile import inspect
from strategies.m1_ea_scenarios import context, signals, trade_for
from strategies.m1_execution import costlier
from strategies.m1_market import Day, QuoteBlock, parse_start, prefix
from strategies.m1_six_exits import GridBook


def sample(moves, side=1):
    start = parse_start("2026-07-15")
    times = np.arange(len(moves))+390
    stamps = [(start+timedelta(minutes=int(t))).isoformat() for t in times]
    c = 350000+side*np.array(moves)
    o = np.r_[c[0], c[:-1]]
    q = QuoteBlock(stamps, o, np.maximum(o, c), np.minimum(o, c), c, np.full_like(c, 20))
    return Day("2026-07-15", q, times, len(c)-1, stamps[-1])


def run_grid(day, side, extra=0, need=1000000):
    tr, _ = trade_for(day, 1, ("grid1", side, 1200))
    now = parse_start(day.date)
    b = GridBook(now, extra, log=True, tight=False)
    b.target = INITIAL+need
    ok = b.step(day, now, (costlier(tr, extra),), {})
    return b if ok else None


class Scenarios(unittest.TestCase):
    def test_closed_references(self):
        d = sample([1, 2, 3])
        ctx = context(d, (["2026-07-14T23:00:00+00:00", "2026-07-15T07:00:00+00:00"],
                          [1, 2], {"2026-07-14": 5, "2026-07-15": 10}))
        self.assertEqual((ctx[0], ctx[1][6], ctx[1][7]), (5, 1, 2))

    def test_grid_cross_and_reversal(self):
        for s in (1, -1):
            d = sample([0, 600, 670, 700, 300, 650, 300, 0], s)
            ctx = 350000, [(600, 350000, 350001)]*25
            e = signals(d, ctx)["grid"]
            self.assertEqual(list(e), [2, 6])
            self.assertEqual(e[2][1], -s)
            self.assertEqual(e[2], signals(prefix(d, 2), ctx)["grid"][2])
            d.times[2:] += 1
            self.assertNotIn(2, signals(d, ctx)["grid"])

    def test_six_fills_one_trade(self):
        for s in (1, -1):
            d = sample([0, 160, 260, 360, 460, 560, 660, 0], s)
            b = run_grid(d, s)
            t = b.log[0]
            self.assertEqual([r[1] for r in t["reductions"]], [3, 3, 4, 3, 3])
            self.assertEqual((b.risk.trades, t["remaining"], t["pnl"]), (1, 4, 7200))
            self.assertEqual(run_grid(d, s, 40).log[0]["pnl"], 6400)
            self.assertIsNotNone(inspect(d, {v: i for i, v in enumerate(d.q.stamps)}, t, INITIAL))

    def test_grouped_levels_stop_before_close(self):
        d = sample([0, 370, -1300, 700, 700])
        t = run_grid(d, 1).log[0]
        self.assertEqual(t["reductions"][0][1], 10)
        self.assertEqual(t["reductions"][0][0], t["exit"])
        self.assertEqual(t["pnl"], 3100-12600)
        d.q.low[1] = 348000
        self.assertFalse(run_grid(d, 1).log[0]["reductions"])

    def test_target_uses_reduced_exposure(self):
        d = sample([0, 360, 460, 560, 660, 0, 0])
        b = run_grid(d, 1, need=7300)
        self.assertEqual(b.log[0]["exit"], d.q.stamps[4])
        self.assertEqual(b.log[0]["pnl"], 7700)

    def test_virtual_adverse_fill_no_real_size_change(self):
        d = sample([0, -300, 300, 600, 0, 0])
        tr, layers = trade_for(d, 1, ("fade", 1, 1500))
        self.assertEqual((tr[4], layers), (3, 1))


if __name__ == "__main__":
    unittest.main()
