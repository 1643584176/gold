import unittest

from strategies.m1_pace import Push, boundary, features, pace, stats


class PaceTest(unittest.TestCase):
    def test_duration_and_exact_efficiency(self):
        prior = Push(0, 5, 10, 20)
        self.assertEqual(pace(prior, Push(6, 4, 10, 18)), "fast")
        self.assertEqual(pace(prior, Push(6, 6, 11, 24)), "slow")
        for minutes, travel in [(4, 22), (5, 20), (6, 18)]:
            self.assertEqual(pace(prior, Push(6, minutes, 11, travel)), "other")

    def test_prefix_and_mirror(self):
        prices = [100, 106, 104, 110, 99, 96, 102, 100, 106, 120, 109]
        times = list(range(len(prices)))
        full = list(features(prices, times, 10))
        self.assertEqual([r["group"] for r in full], ["first", "fast", "slow", "fast"])
        self.assertEqual([r["boundary"] for r in full],
                         ["initial", "initial", "reclaimed", "reclaimed"])
        self.assertEqual((full[2]["level"], full[2]["travel"]), (100, 14))
        for k in range(len(prices)+1):
            self.assertEqual(list(features(prices[:k], times[:k], 10)),
                             [r for r in full if r["bar"] < k])
        mirrored = list(features([-x for x in prices], times, 10))
        for x, y in zip(full, mirrored, strict=True):
            self.assertEqual((x["group"], x["boundary"], x["direction"]),
                             (y["group"], y["boundary"], -y["direction"]))

    def test_gap_between_pushes_and_later_gap(self):
        prices = [100, 110, 115, 104, 95, 105]
        rows = list(features(prices, [0, 1, 9, 10, 11, 12], 10))
        self.assertEqual(rows[0]["missing_before"], 0)
        self.assertEqual(rows[1]["group"], "gap")
        self.assertEqual(rows[2]["group"], "other")
        self.assertEqual(rows[2]["boundary"], "gap")

    def test_break_is_strict_and_touch_counts_as_recovery(self):
        self.assertEqual(boundary(100, 100, 112, 1), "held")
        self.assertEqual(boundary(100, 90, 100, 1), "reclaimed")
        self.assertEqual(boundary(100, 115, 105, -1), "outside")

    def test_stress_removes_dates_not_trades(self):
        rows = [dict(date=str(i), gross=100, follow=100, fade=-200)
                for i in [1, 1, 2, 3, 4, 5, 6]]
        result = stats(rows)["follow"]
        self.assertEqual((result["ex_top5"], result["extra4"], result["extra8"]),
                         (100, -2100, -4900))
