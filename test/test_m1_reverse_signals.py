import unittest
from collections import Counter, deque
from datetime import timedelta

import numpy as np

from strategies.m1_accounts import INITIAL
from strategies.m1_execution import diagnostic, net, order
from strategies.m1_lot_size import SizeBook
from strategies.m1_market import Day, QuoteBlock, parse_start
from strategies.m1_reverse_signals import mirror, opposite, retries, third_leg
from strategies.m1_window_ceiling import rolling


def session(start=420, length=65, offset=0):
    now = parse_start("2025-01-02")+timedelta(days=offset)
    stamps = [(now+timedelta(minutes=start+i)).isoformat() for i in range(length)]
    price = np.full(length, 200000)
    quotes = QuoteBlock(stamps, price, price+10, price-10, price.copy(), np.full(length, 20))
    return Day(stamps[0][:10], quotes, np.arange(start, start+length), length-1, stamps[-1])


class ReverseTests(unittest.TestCase):
    def test_mirror_uses_signal_spread_and_custom_distance(self):
        day = session()
        day.q.spread[0] = 37
        for side in (-1, 1):
            tr = order(day, 1, side, distance=150)
            rev = mirror(day, tr)
            self.assertEqual(rev[3], 200187 if side > 0 else 199850)
            self.assertEqual(mirror(day, rev)[:6], tr[:6])
            self.assertLess(net(rev), 0)
            self.assertLess(net(tr), 0)

    def test_reverse_cannot_stack_orders_or_reenter_on_exit_bar(self):
        day = session()
        day.q.low[2] -= 1100
        day.q.high[5] += 1100
        seq = tuple(order(day, k, d) for k, d in ((1, 1), (5, -1), (6, 1)))
        stats = Counter()
        rev = opposite(day, seq, stats)
        self.assertEqual([(t[0], t[1], t[4]) for t in rev], [(1, -1, 5), (6, -1, 64)])
        self.assertEqual(stats["occupied"], 1)

    def test_early_trade_retains_scheduled_exit_after_original_stop(self):
        day = session(start=330)
        day.q.low[3] -= 1100
        tr = order(day, 1, 1)
        self.assertEqual(tr[4], 3)
        self.assertEqual(mirror(day, tr)[4], 15)

    def test_new_box_starts_after_the_reverse_stop(self):
        day = session()
        day.q.high[3] += 1200
        day.q.close[34] += 100
        day.q.high[34] += 100
        first = mirror(day, order(day, 1, 1))
        self.assertEqual(first[4], 3)
        seq = retries(day, first, deque(maxlen=20), Counter())
        self.assertEqual([tr[:2] for tr in seq], [(35, -1)])

    def test_third_trade_flips_independent_break(self):
        day = session()
        day.q.low[2] -= 1100
        day.q.op[3:18] -= 200
        day.q.close[3:18] -= 200
        day.q.high[3:18] -= 200
        day.q.low[3:18] -= 200
        day.q.close[18] -= 100
        day.q.low[18] -= 100
        seq = third_leg(day, order(day, 1, 1))
        self.assertEqual(seq[1][:2], (19, -1))

    def test_rolling_guard_and_micro_preserve_direction(self):
        def planner(day, base, info, modes):
            return {"reverse": (mirror(day, base[0]),)}

        for finishing in (False, True):
            books = []

            def factory(now, mode):
                b = SizeBook(now, 20, log=True)
                b.finishing = finishing
                b.risk.balance = INITIAL+(1000000 if finishing else -200000)
                books.append(b)
                return b

            day = session()
            row = {"base": [list(t) for t in diagnostic(day, (order(day, 1, 1),))]}
            rolling([(day, row)], modes=("reverse",), planner=planner,
                    book_factory=factory, own_signals=True)
            self.assertEqual(books[0].log[0]["side"], -1)
            self.assertEqual(books[0].log[0]["ounces"], 1 if finishing else 20)
