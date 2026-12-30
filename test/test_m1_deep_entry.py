import unittest
from types import SimpleNamespace

import numpy as np

from strategies.m1_deep_entry import detect, insert, placement, planner


def day_for(side=1):
    path = 100000+side*np.array([0, 100, 500, 400, 300, 320, 400, 410, 430, 450, 460])
    q = SimpleNamespace(op=np.r_[path[0], path[:-1]], close=path, high=path+1,
                        low=path-1, spread=np.full(len(path), 20), stamps=list("abcdefghijk"))
    return SimpleNamespace(q=q, times=np.arange(len(path))+400, cutoff=10, date="test")


def original(k, j):
    return k, 1, 100, 50, j


class DeepEntryTest(unittest.TestCase):
    def test_end_of_prefix_and_intervening_trade(self):
        day = day_for()
        q = day.q
        def find(stop, orders):
            return detect(q.op[:stop], q.close[:stop], day.times[:stop], 100, orders)
        self.assertIsNone(find(4, ()))
        self.assertEqual(find(5, ()), (4, 3, 1, 100400))
        self.assertEqual(find(9, (original(7, 8),)), find(5, ()))
        self.assertIsNone(find(9, (original(4, 4),)))
        self.assertIsNone(find(9, (original(2, 4),)))
        self.assertEqual(find(9, (original(2, 3),)), find(5, ()))

    def test_same_open_priority_and_no_entry_across_gap(self):
        run = planner({"test": 100})
        day = day_for()
        base = (original(5, 9),)
        info = {}
        self.assertEqual(run(day, base, info, ("base", "deep"))["deep"], base)
        self.assertEqual(info["skip"], "original_first")
        day.times[5:] += 2
        info = {}
        run(day, base, info, ("base", "deep"))
        self.assertEqual(info["skip"], "gap")

    def test_stop_before_same_bar_close_and_pending_exit_priority(self):
        for d in (1, -1):
            day = day_for(d)
            q = day.q
            target = q.close[3]
            extreme = q.low if d == 1 else q.high
            extreme[7] = 100000
            trade, reason = placement(day, 5, d, target)
            self.assertEqual((trade[4], reason), (7, "return"))
            self.assertEqual(trade[5], q.op[7]+(20 if d < 0 else 0))
            extreme[6] = 100000
            trade, reason = placement(day, 5, d, target)
            self.assertEqual((trade[4], reason), (6, "stop"))
            self.assertEqual(trade[5], trade[3])
            q.op[5] = target
            self.assertIsNone(placement(day, 5, d, target))

    def test_lost_regular_trade_removes_its_retries(self):
        day = day_for()
        base = (original(6, 7), original(9, 10))
        trade = original(5, 7)
        self.assertEqual(insert(day, base, trade), (trade,))
        day.times[6] = 300
        self.assertEqual(insert(day, base, trade), (trade, base[1]))
        day.times[6] = 406
        early_exit = original(4, 5)
        self.assertEqual(insert(day, base, early_exit), (early_exit, *base))
