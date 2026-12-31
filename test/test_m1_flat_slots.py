import unittest
from itertools import product

import numpy as np

from strategies.m1_flat_slots import explain, opportunity, timeline
from strategies.m1_market import Day, QuoteBlock


def session(bids):
    bid = np.array(bids)
    labels = [str(k) for k in range(len(bid))]
    q = QuoteBlock(labels, bid, bid, bid, bid, 20+np.arange(len(bid))*3)
    return Day("session", q, np.arange(len(bid)), len(bid)-1, labels[-1])


class FlatSlotsTest(unittest.TestCase):
    def test_both_directions_match_all_pairs_including_previous_spread(self):
        for prices in product((10000, 10060, 10140), repeat=4):
            d = session((8000, *prices, 13000))
            best = 0
            for i in range(1, 5):
                for j in range(i+1, 5):
                    for side in (1, -1):
                        spread = d.q.spread[i-1 if side == 1 else j-1]
                        net = (side*(d.q.op[j]-d.q.op[i])-spread-40)*20
                        best = max(best, net)
            row = opportunity(d, 1, 4)
            self.assertEqual(row["net"] if row else 0, best)

    def test_never_use_the_booked_entry_or_exit_bar(self):
        d = session([7000, 10000, 10100, 20000, 100, 11000, 10600])
        t = dict(entry="3", exit="4", side=-1, price=20000, ounces=20, pnl=100)
        a, _, b = timeline(d, [t])
        self.assertEqual((a[1]["entry"], a[1]["exit"]), ("1", "2"))
        self.assertEqual((b[1]["entry"], b[1]["exit"]), ("5", "6"))

    def test_only_one_extra_trade_each_day_and_no_credit_from_the_future(self):
        d = [("before", dict(net=300000)), ("booked", dict(net=0, peak=500000)),
             ("between", dict(net=600000)), ("booked", dict(net=-500000, peak=0)),
             ("after", dict(net=900000))]
        bank, out = explain([d])
        self.assertEqual(bank, -500000)
        self.assertEqual(out["any"]["best_mark"], 800000)
        self.assertEqual(out["any"]["best"], 600000)
        self.assertIsNone(out["any"]["marked"])
        bank, out = explain([d, [("empty", dict(net=650000))]])
        self.assertEqual(out["any"]["settled"], 2)
        self.assertIsNone(out["empty"]["settled"])

    def test_quoted_gap_is_recorded(self):
        day = session([5000, 5000, 5500])
        day.times[2] += 5
        self.assertTrue(opportunity(day, 1, 2)["gap"])
        self.assertIsNone(opportunity(day, 1, 1))
