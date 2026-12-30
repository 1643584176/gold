import unittest

from strategies.m1_accounts import INITIAL, deadline, defensive, reset_if_due
from strategies.m1_deadline_study import audit, duration, stage_target
from strategies.m1_execution import order
from strategies.m1_first_target import horizons
from strategies.m1_lot_size import LoggedRisk, SizeBook
from strategies.m1_market import parse_start, session


class DeadlineTest(unittest.TestCase):
    def test_incomplete_observation_excluded_even_on_early_success(self):
        rows = [dict(available=10, hit=4), dict(available=50, hit=14),
                dict(available=15, hit=15), dict(available=14, hit=0)]
        self.assertEqual(horizons(rows, 14), dict(full=3, partial=1, reached=1))

    def test_lower_second_target_exits_and_one_pair_counts_once(self):
        book = SizeBook(parse_start("2020-01-01"), 20)
        book.deadline_days = None
        for i, d in enumerate(("2020-01-08", "2020-01-16", "2020-01-24")):
            day = session([[f"{d}T{t}:00+00:00", p, p, p, p, 1, 20]
                           for t, p in zip(("06:00", "06:01", "06:02", "06:03", "21:30"),
                                           (1500, 1500, 1760, 1800, 2020))])
            book.target = stage_target(len(book.accounts))
            book.opened.update(f"2020-01-{j:02}" for j in range(2+8*i, 5+8*i))
            self.assertTrue(book.step(day, parse_start(d), (order(day, 1, 1),), {}))
            self.assertEqual(book.accounts[i][1][11:16], "06:03" if i == 1 else "21:30")
        book.finish(parse_start("2020-01-25"), "pending")
        score = audit(book, paired=True)
        self.assertEqual((score["first"], score["passed"], score["pending_stage"]), (2, 1, 2))
        self.assertEqual(score["durations"], [16])
        self.assertEqual(score["pending_total_days"], 10)

    def test_original_clock_and_alternate_defense(self):
        book = SizeBook(parse_start("2020-01-01T16:06:00+00:00"), 20)
        self.assertEqual(deadline(book), parse_start("2020-01-15"))
        book.deadline_days = 90
        book.risk.balance = INITIAL-200000
        reset_if_due(book, parse_start("2020-01-15"))
        self.assertTrue(defensive(book, parse_start("2020-01-15")))
        self.assertFalse(defensive(book, parse_start("2020-03-31")))
        reset_if_due(book, parse_start("2020-03-31"))
        self.assertEqual(book.start, parse_start("2020-03-31"))
        self.assertEqual(duration(book.accounts[0]), 90)

    def test_no_timeout_still_requires_four_days_and_regular_micro_signal(self):
        book = SizeBook(parse_start("2020-01-01"), 20)
        book.deadline_days = None
        book.opened.update(("2020-01-02", "2020-01-03", "2020-01-06"))
        book.risk = LoggedRisk()
        book.risk.audit, book.risk.date = book, None
        book.risk.balance = INITIAL+1000100
        book.finish(parse_start("2020-01-06T09:00:00+00:00"), "target_reached")
        reset_if_due(book, parse_start("2020-05-07"))
        self.assertTrue(book.finishing)
        day = session([[f"2020-05-07T{t}:00+00:00", 1700, 1700, 1700, 1700, 1, 20]
                       for t in ("05:58", "05:59", "06:00", "06:01", "06:02", "21:30")])
        self.assertTrue(book.step(day, parse_start(day.date), [(1, 1), (2, 1)], {}))
        self.assertEqual(book.micro[0]["entry"], day.q.stamps[2])
        self.assertEqual(book.accounts[0][2], "target_reached")
        self.assertEqual(book.counts, [4])

    def test_no_completed_accounts_leave_pending_equity_visible(self):
        book = SizeBook(parse_start("2020-01-01"), 20)
        book.deadline_days = None
        book.finish(parse_start("2020-12-31"), "pending")
        result = audit(book)
        self.assertEqual((result["ended"], result["tail_days"]), (0, 366))
        self.assertIsNone(result["median"])
