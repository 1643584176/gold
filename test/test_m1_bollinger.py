import unittest

import numpy as np

from strategies.m1_accounts import reset_if_due
from strategies.m1_bollinger import action, bands, crosses, entries, fixed, plans
from strategies.m1_bollinger_replay import CachedBook
from strategies.m1_bollinger_review import verify
from strategies.m1_execution import costlier, net, order
from strategies.m1_lot_size import SizeBook
from strategies.m1_market import Day, QuoteBlock, parse_start, prefix


def sample(tail, gap=None, date="2023-03-21"):
    c = np.array([0]*20+list(tail)+[0])+200000
    op = np.r_[c[0], c[:-1]]
    times = np.arange(len(c))+420
    if gap is not None:
        times[gap:] += 2
    stamps = [f"{date}T{t//60:02}:{t%60:02}:00+00:00" for t in times]
    q = QuoteBlock(stamps, op, np.maximum(op, c)+2, np.minimum(op, c)-2, c, np.full(len(c), 20))
    return Day(date, q, times, len(c)-1, stamps[-1])


class BollingerTest(unittest.TestCase):
    def test_exact_two_sigma_does_not_break(self):
        c = [0]*16+[100]*4
        self.assertEqual(action(c), 0)
        self.assertEqual(bands(c)[1][-1], 0)
        self.assertEqual(action(c[:-1]+[101]), -1)
        self.assertEqual(action([0]*20), 0)

    def test_mirror_and_no_repeat_while_outside(self):
        for s in (-1, 1):
            day = sample([-100*s, -110*s, -115*s, 0, 0])
            self.assertEqual(list(crosses(day, bands(day.q.close[:day.cutoff])[1])), [(21, s)])
            cut = prefix(day, 21)
            self.assertEqual(list(crosses(cut, bands(cut.q.close)[1])), [(21, s)])
            self.assertEqual(list(entries(day))[0][:3], (21, s, 24))
            tr = fixed(day, 21, s, 500)
            self.assertEqual(s*(tr[2]-tr[3]), 500)

    def test_cross_cannot_enter_at_a_gap_or_liquidation(self):
        for gap in (16, 21):
            self.assertFalse(list(entries(sample([-100, -100, 0], gap=gap))))
        self.assertFalse(list(entries(sample([-100]))))

    def test_midline_can_move_to_a_loss(self):
        day = sample([-100]+[-200]*19+[-200, -200])
        base = (order(day, 21, -1),)
        seq, tags, _, info, _ = plans(day, base, 500)
        tr = seq["solo"][0]
        self.assertLess(net(tr), 0)
        self.assertEqual(info[day.q.stamps[21]]["reason"], "middle")
        self.assertEqual(tr[4], 41)
        self.assertFalse(tags["combined"])
        self.assertEqual(seq["combined"][0][1], -1)

    def test_stop_priority_and_next_open_exit(self):
        day = sample([-100, 0, 0])
        base = (order(day, 1, 1),)
        day.q.low[22] -= 800
        tr = plans(day, base, 500)[0]["solo"][0]
        self.assertEqual((tr[4], tr[5]), (22, day.q.op[22]))
        day.q.low[21] -= 800
        tr = plans(day, base, 500)[0]["solo"][0]
        self.assertEqual((tr[4], net(tr)), (21, -10600))
        day.q.spread[20] = 500
        self.assertIsNone(fixed(day, 21, 1, 500))

    def test_raw_fill_check_rejects_early_exit_and_wrong_stop(self):
        day = sample([-100, -110, 0, 0])
        paths, _, _, info, _ = plans(day, (order(day, 1, -1),), 500)
        tr = paths["solo"][0]
        k, s, p, stop, j, out = tr[:6]
        row = info[day.q.stamps[k]]
        t = dict(row, price=p, stop=stop, side=s, fill=out-10, event="middle", ounces=20, pnl=net(tr))
        self.assertEqual(verify(day, t, k, j, 500), 1200)
        self.assertIsNone(verify(day, t, k, j-1, 500))
        self.assertIsNone(verify(day, dict(t, stop=stop-1), k, j, 500))

    def test_empty_standalone_does_not_borrow_original(self):
        day = sample([0, 0, 0])
        paths, _, reduced, _, _ = plans(day, (order(day, 1, 1),), 500)
        self.assertEqual((paths["solo"], reduced["solo"]), ((), ()))
        self.assertEqual(len(paths["combined"]), 1)

    def test_cached_and_direct_accounts_match_across_days(self):
        for cost in (0, 20, 40):
            start = parse_start("2023-03-21")
            books = [cls(start, 20, cost) for cls in (CachedBook, SizeBook)]
            for n in range(18):
                day = sample([-100, -150, 0, 10, 130, 0, 0], date=f"2023-04-{n+1:02}")
                seq = plans(day, (order(day, 1, 1),), 500)[0]["solo"]
                for b in books:
                    now = parse_start(day.date)
                    reset_if_due(b, now)
                    self.assertTrue(b.step(day, now, tuple(costlier(t, cost) for t in seq), {}))
                for f in ("balance", "minimum", "possible_peak", "possible_dd", "daily_loss", "trades"):
                    self.assertEqual(getattr(books[0].risk, f), getattr(books[1].risk, f))
            self.assertEqual(books[0].record(), books[1].record())
            self.assertEqual(books[0].daily, books[1].daily)
