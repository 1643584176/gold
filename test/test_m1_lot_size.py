import unittest
from datetime import timedelta

import numpy as np

from strategies.m1_accounts import INITIAL, PathBook
from strategies.m1_execution import costlier, order
from strategies.m1_lot_size import SizeBook, fill
from strategies.m1_market import Day, QuoteBlock, parse_start


def sample(date="2025-01-02", jump=0):
    stamps = [f"{date}T07:0{i}:00+00:00" for i in range(6)]
    closes = np.full(6, 200000)
    closes[1:] += jump
    op = np.r_[closes[0], closes[:-1]]
    q = QuoteBlock(stamps, op, np.maximum(op, closes), np.minimum(op, closes), closes,
                   np.full(6, 20))
    return Day(date, q, np.arange(420, 426), 5, stamps[-1])


class SizeTests(unittest.TestCase):
    def test_proportional_costs_and_slippage(self):
        day = sample()
        for side in (1, -1):
            tr = order(day, 1, side)
            self.assertEqual(fill(tr, 20, INITIAL, INITIAL)[2], -1200)
            self.assertEqual(fill(tr, 50, INITIAL, INITIAL)[2], -3000)
            self.assertEqual(fill(costlier(tr, 8), 50, INITIAL, INITIAL)[2], -3400)

    def test_new_size_changes_time_of_target_exit(self):
        day = sample(jump=20060)
        tr = order(day, 1, 1)
        self.assertEqual(fill(tr, 50, INITIAL, INITIAL), (2, 220050, 1000000, True))
        self.assertEqual(fill(tr, 20, INITIAL, INITIAL), (5, 220050, 400000, False))
        self.assertFalse(fill(costlier(tr, 8), 50, INITIAL, INITIAL)[3])

    def test_risk_guard_rejects_order_without_counting_a_day(self):
        day = sample()
        now = parse_start(day.date)
        book = SizeBook(now, 50)
        tr = order(day, 1, 1, distance=10000)
        self.assertTrue(book.step(day, now, (tr,), {}))
        self.assertEqual(book.skipped, [day.q.stamps[1]])
        self.assertEqual((book.opened, book.risk.trades, book.daily[day.date]), (set(), 0, 0))

    def test_prague_opening_days_and_micro_size(self):
        now = parse_start("2025-01-02")
        book = SizeBook(now, 50, log=True)
        for n in range(4):
            ts = now+timedelta(days=n)
            day = sample(ts.date().isoformat(), 21000 if not n else 0)
            self.assertTrue(book.step(day, ts, (order(day, 1, 1),), {}))
        self.assertEqual([t["ounces"] for t in book.log], [50, 1, 1, 1])
        self.assertEqual([t["commission"] for t in book.micro], [20]*3)
        self.assertEqual(book.counts, [4])
        self.assertEqual(book.accounts[0][2], "target_reached")

    def test_base_ledger_equality(self):
        now = parse_start("2025-01-02")
        ref, book = PathBook(now), SizeBook(now, 20)
        for n in range(18):
            ts = now+timedelta(days=n)
            day = sample(ts.date().isoformat(), 500 if n % 2 else -1800)
            pair = (order(day, 1, 1),)
            for b in (ref, book):
                self.assertTrue(b.step(day, ts, pair, {}))
        for b in (ref, book):
            b.finish(parse_start(day.last), "pending")
        self.assertEqual(book.record(), ref.record())
        self.assertEqual(book.daily, ref.daily)
        self.assertEqual(book.peaks, ref.peaks)
