import unittest

from strategies.m1_pass_review import breakdown, pool


class PassReviewTest(unittest.TestCase):
    def test_pending_and_timeout_profit_never_count_as_wins(self):
        rows = [["a", "b", "target_reached", 1000000],
                ["c", "d", "failed_timeout", 30000],
                ["e", "f", "failed_timeout", -20000],
                ["g", "h", "pending", 100]]
        ledger = [rows, [4, 8, 9, 1], [], [], [1001000, 500000, 1000, 100], {"sum": 1010100}]
        report = breakdown(ledger)
        self.assertEqual((report["passed"], report["ended"]), (1, 3))
        self.assertEqual(report["below_half"], 1)
        self.assertEqual(report["net"]["positive"], 30000)
        self.assertEqual(report["min_timeout_days"], 8)
        ledger[1][0] = 3
        self.assertIsNone(breakdown(ledger))

    def test_same_start_cannot_count_twice_and_distinct_starts_may_overlap(self):
        dates = ["2025-01-01", "2025-01-02", "2025-01-03"]
        a = [[s, "2025-01-08", "target_reached" if i == 0 else "failed_timeout"]
             for i, s in enumerate(dates)]
        b = [a[0], [dates[1], "2025-01-09", "target_reached"], a[2]]
        report = pool(dates, [a, b])
        self.assertEqual(report["covered"], dates[:2])
        self.assertEqual(report["missed"], dates[2:])
        self.assertEqual(len(report["disjoint"]), 1)
        self.assertIsNone(pool(dates, [a, b[1:]]))


if __name__ == "__main__":
    unittest.main()
