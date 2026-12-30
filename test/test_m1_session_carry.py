import unittest

from strategies.m1_clock_attribution import classify
from strategies.m1_first_clock import winner
from strategies.m1_market import prefix, session
from strategies.m1_platform_clock import decision_day
from strategies.m1_session_carry import live_stop, morning_trade, paper_entry


def sample():
    def rows(date, times):
        return session([[date+"T"+t+":00+00:00", 2000, 2001, 1999, 2000, 1, 20] for t in times])
    prior = rows("2024-01-30", ("23:56", "23:57", "23:58", "23:59"))
    today = rows("2024-01-31", ("00:00", "00:01", "03:45", "19:45", "21:30"))
    return decision_day(today, prior, "platform")


class CarryTest(unittest.TestCase):
    def test_signal_from_closed_minutes_and_separate_stop_bases(self):
        day = sample()
        day.q.close[3] += 100
        view = prefix(day, 4)
        self.assertEqual(paper_entry(view, 198000, True, False), (2, 1))
        stop, reason = live_stop(view, (2, 1))
        self.assertEqual((stop, reason), (199000, "live"))
        carry = morning_trade(day, 4, 1, stop, "carry")
        restart = morning_trade(day, 4, 1, stop, "restart")
        self.assertEqual(carry[:5], (4, 1, 200030, 199000, 6))
        self.assertEqual(restart[3], 199099)
        day.q.low[4] = 198000
        self.assertEqual(live_stop(prefix(day, 4), (2, 1)), (stop, "live"))
        self.assertEqual(morning_trade(day, 4, 1, stop, "carry")[4], 4)

    def test_stopped_or_unobserved_paper_path_is_not_revived(self):
        day = sample()
        day.q.low[2] = 199000
        self.assertEqual(live_stop(prefix(day, 4), (1, 1)), (None, "stopped"))
        day.q.high[3] = 201000
        self.assertEqual(live_stop(prefix(day, 4), (1, -1)), (None, "stopped"))
        day.times[1] -= 1
        self.assertEqual(live_stop(prefix(day, 4), (1, 1)), (None, "gap"))

    def test_opening_gap_cannot_restart_a_broken_idea(self):
        day = sample()
        day.q.op[4] = 198500
        for mode in ("carry", "restart"):
            self.assertIsNone(morning_trade(day, 4, 1, 199000, mode))
            self.assertIsNone(morning_trade(day, 6, 1, 199000, mode))

    def test_first_signal_and_tie_rule(self):
        self.assertIsNone(winner(3, 5, 2))
        self.assertEqual(winner(3, 5, 3), winner(3, None, 3))
        self.assertEqual(winner(3, 3, 3), "platform")
        self.assertEqual(winner(6, 4, 5), "utc")
        self.assertEqual(winner(None, 4, 4), "utc")

    def test_retry_attribution_requires_matching_stop_and_fill(self):
        first = dict(entry="09:30", side=1, price=500, stop=450, exit="10:00", fill=440, pnl=-1600)
        second = dict(entry="11:00", side=1, price=510, stop=460, exit="12:00", fill=800, pnl=5400)
        a, b = [[], [first]], [[], [first, second]]
        self.assertEqual(classify(a, b)["retry"], "same_stop_platform")
        b[1][0] = dict(first, stop=455)
        self.assertEqual(classify(a, b)["retry"], "different_stop_platform")
        self.assertEqual(classify(a, b)["extra"], 5400)


if __name__ == "__main__":
    unittest.main()
