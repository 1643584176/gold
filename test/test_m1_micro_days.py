import unittest

import numpy as np

from strategies.m1_market import Day, QuoteBlock, parse_start
from strategies.m1_accounts import INITIAL, TARGET, MicroDays, timed_fill
from strategies.m1_execution import cut, order


def session(date="2026-01-30", move=0):
    stamps = [f"{date}T07:0{n}:00+00:00" for n in range(6)]
    price = np.full(6, 200000)
    price[3:] += move
    q = QuoteBlock(stamps, price, price+10, price-10, price.copy(), np.full(6, 20))
    return Day(date, q, np.arange(420, 426), 5, stamps[-1])


def early(extra=460):
    book = MicroDays(parse_start("2026-01-28"))
    book.opened.update(["2026-01-28", "2026-01-29"])
    book.risk.balance = TARGET+extra
    book.finish(parse_start("2026-01-29"), "target_reached")
    return book


def run_day(book, day):
    return book.step(day, parse_start(day.date), (order(day, 1, 1), order(day, 4, -1)), {})


class MicroDaysTest(unittest.TestCase):
    def test_optional_early_entry_cannot_supply_a_missing_day(self):
        day = session()
        day.times[:2] = [300, 301]
        day.q.stamps[:2] = [f"{day.date}T05:0{i}:00+00:00" for i in (0, 1)]
        optional, regular = cut(order(day, 1, -1), 2), order(day, 3, 1)
        book = early()
        self.assertTrue(book.step(day, parse_start(day.date), (optional,), {}))
        self.assertEqual(book.daily[day.date], 0)
        self.assertEqual(len(book.opened), 2)
        self.assertFalse(book.micro)
        self.assertTrue(book.step(day, parse_start(day.date), (optional, regular), {}))
        self.assertEqual(book.micro[0]["entry"], day.q.stamps[3])
        self.assertEqual(book.micro[0]["side"], 1)
        self.assertEqual(book.micro[0]["minutes"], 2)

    def test_one_ounce_costs_open_and_close_spreads(self):
        day = session(move=100)
        day.q.spread[2] = 45
        buy = timed_fill(day, 1, 1)
        sell = timed_fill(day, 1, -1)
        self.assertEqual((buy["minutes"], buy["price"], buy["fill"], buy["pnl"]),
                         (2, 200030, 200090, 40))
        self.assertEqual((sell["price"], sell["fill"], sell["pnl"]), (199990, 200155, -185))
        self.assertEqual(timed_fill(day, 1, 1, fee=200)["pnl"], -340)

    def test_one_order_per_date_and_only_two_missing_dates(self):
        book = early()
        self.assertTrue(run_day(book, session()))
        self.assertTrue(run_day(book, session()))
        self.assertEqual(len(book.micro), 1)
        self.assertEqual(book.risk.balance, TARGET+400)
        self.assertTrue(run_day(book, session("2026-02-02")))
        self.assertEqual(book.counts, [4])
        self.assertEqual(book.accounts[0][2:4], ("target_reached", TARGET+340-INITIAL))
        self.assertEqual(book.accounts[0][7], 2)
        self.assertFalse(book.finishing)
        self.assertEqual([x["days"] for x in book.micro], [3, 4])

    def test_dropped_below_target_resumes_normal_size_next_session(self):
        book = early(extra=50)
        self.assertTrue(run_day(book, session()))
        self.assertTrue(run_day(book, session("2026-02-02")))
        self.assertFalse(book.finishing)
        self.assertFalse(book.accounts)
        self.assertEqual(book.risk.balance, TARGET-70)
        self.assertTrue(run_day(book, session("2026-02-03")))
        self.assertEqual(len(book.micro), 2)
        self.assertEqual(book.risk.balance, TARGET-70-1200)

    def test_unrealized_loss_uses_one_ounce_and_only_live_candles(self):
        day = session()
        day.q.low[2] -= 1000
        day.q.low[3] -= 4000
        book = early()
        self.assertTrue(run_day(book, day))
        self.assertEqual(book.risk.daily_loss, 1050)

    def test_elapsed_minutes_not_number_of_quotes(self):
        day = session()
        day.times[2:] += 3
        day.q.stamps[2] = "2026-01-30T07:05:00+00:00"
        fill = timed_fill(day, 1, 1)
        self.assertEqual((fill["exit_index"], fill["minutes"]), (2, 4))
        self.assertEqual(timed_fill(session(), 4, 1)["minutes"], 1)

    def test_expired_account_does_not_pass_micro_state_to_next_account(self):
        book = early()
        self.assertTrue(run_day(book, session("2026-02-11")))
        self.assertFalse(book.finishing)
        self.assertFalse(book.micro)
        self.assertEqual(book.accounts[0][2], "failed_timeout")
        self.assertEqual(book.risk.balance, INITIAL-1200)
