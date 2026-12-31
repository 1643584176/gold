import unittest
from datetime import date, timedelta
from itertools import product

from strategies.m1_pass_capacity import calendar
from strategies.m1_ten_capacity_audit import available_days, backward, independent_score, witnesses


class CapacityAuditTest(unittest.TestCase):
    def test_winner_uses_its_whole_date_timeout_leaves_new_date_free(self):
        days = {"2020-03-05": 101, "2020-03-06": 202, "2020-03-07": 303}
        account = ["2020-03-05T06:01", "2020-03-06T07:00"]
        winner = ["2020-02-27", "2020-03-05T06:00", "target_reached"]
        expired = ["2020-02-20", "2020-03-04T23:59", "failed_timeout"]
        self.assertEqual(available_days(days, account, winner), [202])
        self.assertEqual(available_days(days, account, expired), [101, 202])

    def test_all_open_schedules_match_exhaustive_selection(self):
        buy, sell = [106, 93, 127, 96, 109], [100, 85, 120, 90, 102]
        for available in product((0, 2), repeat=5):
            def brute(k):
                best = 0
                for i in range(k, 4):
                    if not available[i]:
                        continue
                    for j in range(i+1, 5):
                        best = max(best, max(sell[j]-buy[i], sell[i]-buy[j])+brute(j))
                return best
            self.assertEqual(backward(buy, sell, available), brute(0))

    def test_start_dates_are_disjoint_and_tail_is_excluded(self):
        start = date(2020, 1, 1)
        for n, forced in ((40, 0), (41, 1), (54, 1), (55, 2)):
            result = witnesses([0]*n, start)
            self.assertEqual(result["forced"], forced)
            self.assertEqual(result["runs"][0]["first"], "2020-01-14")
        rec = witnesses([1]*41, start, target=14)
        self.assertEqual(rec["runs"], [])

    def test_forward_optimum_with_holidays_and_used_dates(self):
        begin = date(2020, 1, 1)
        profits = [None if i % 7 > 4 else (28 if 15 <= i < 35 else 2) for i in range(64)]
        data = {(begin+timedelta(days=i)).isoformat(): {"k": v}
                for i, v in enumerate(profits) if v is not None}
        outcomes = calendar(data, begin.isoformat(), "k", target=100)["offsets"]
        for i, r in enumerate(outcomes):
            args = profits[i:], r["wins"], r["timeouts"]
            self.assertEqual(independent_score(*args, target=100), 0)
            self.assertGreater(independent_score(args[0], args[1], args[2]+1, target=100), 0)
