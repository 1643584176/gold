import unittest

from strategies.m1_directional import changes, legs, pnl, structure
from strategies.m1_market import session, prefix
from strategies.m1_execution import cut, net, order


def example():
    prices = [100, 101, 102, 101, 103, 102, 101, 100, 99, 98]
    times = ["10:00", "10:01", "10:02", "10:04", "10:05", "10:06",
             "10:07", "10:08", "10:09", "21:30"]
    return session([[f"2026-12-22T{t}:00+00:00", p+0.1, p+0.2, p, p, 1, 20+i]
                    for i, (p, t) in enumerate(zip(prices, times))])


class DirectionalTest(unittest.TestCase):
    def test_first_confirmation_and_prefix(self):
        day = example()
        expected = [(0, 2, 1), (4, 6, -1)]
        for k in range(1, day.cutoff+1):
            self.assertEqual(list(changes(prefix(day, k).q.close, 200)),
                             [x for x in expected if x[1] < k])

    def test_extremes_gap_and_cutoff(self):
        day = example()
        q = day.q
        up, down = legs(day, [1600]*20, [[q.stamps[1], q.stamps[3]]])
        self.assertEqual((up["idle"], down["idle"]), (0, 1))
        self.assertEqual(up["confirmed"], "2026-12-22T10:03:00+00:00")
        self.assertEqual(up["entry"], q.stamps[3])
        self.assertEqual(up["exit"], down["entry"])
        self.assertEqual(up["missing_minutes"], 1)
        self.assertEqual((up["amplitude"], up["drawdown"]), (300, 100))
        self.assertEqual((up["favorable"], up["adverse"], up["best_close_net_oz"]),
                         (190, 10, 128))
        self.assertEqual(down["exit"], q.stamps[day.cutoff])
        self.assertEqual(down["best_close_net_oz"], 110-28-40)
        self.assertEqual(down["peak_bar"], q.stamps[8])

    def test_execution_parity(self):
        day = example()
        for k, j in [(3, 7), (7, day.cutoff)]:
            for side in (-1, 1):
                trade = cut(order(day, k, side, distance=5000), j)
                self.assertEqual(pnl(day.q, k, j, side), net(trade))

    def test_take_waits_for_next_open(self):
        day = example()
        day.q.op[3] = 10100
        up, down = legs(day, [1600]*20)
        self.assertEqual(up["take_exit"], day.q.stamps[5])
        self.assertEqual(up["take_net"], net(cut(order(day, 3, 1, distance=5000), 5)))
        self.assertEqual(down["take_exit"], down["exit"])

    def test_confirmed_pivots(self):
        self.assertEqual(structure([10, 15, 11], 1), "initial")
        self.assertEqual(structure([15, 10, 16, 11], 1), "aligned")
        self.assertEqual(structure([10, 15, 11, 16], -1), "opposed")
        self.assertEqual(structure([15, 10, 15, 11], 1), "mixed")

    def test_last_bar_cannot_open(self):
        day = example()
        day.q.close[8] = 10500
        self.assertEqual(list(legs(day, [3200]*20)), [])
