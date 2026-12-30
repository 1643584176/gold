import unittest

from strategies.m1_execution import costlier, net, order
from strategies.m1_market import prefix, session
from strategies.m1_return_path import inspect, replace, signal


def sample(side=1):
    moves = [0, 320, 410, 380, 500, 440, 290, 250, 120, 100, 0]
    rows = []
    for j, move in enumerate(moves):
        start = 2000+side*moves[max(0, j-1)]/100
        end = 2000+side*move/100
        rows.append([f"2024-06-04T06:{j:02}:00+00:00", start, max(start, end),
                     min(start, end), end, 1, 20])
    return session(rows)._replace(cutoff=10)


class ReturnPathTest(unittest.TestCase):
    def test_clipped_band_mirror_and_truncated_signal(self):
        for side in (1, -1):
            day = sample(side)
            self.assertIsNone(signal(prefix(day, 6), 1, side, 100))
            hit = signal(prefix(day, 7), 1, side, 100)
            self.assertEqual((hit["peak"], hit["bar"], hit["push"], hit["back"]), (4, 6, 260, 200))
            self.assertEqual(hit["level"], 200000+side*300)
            self.assertEqual(signal(day, 1, side, 100), hit)

    def test_exit_precedes_confirmation_and_costs_apply_to_both(self):
        day = sample()
        base = (order(day, 1, 1),)
        row = inspect(day, base, 100)
        plain = replace(day, base, row, "reverse")
        self.assertEqual((plain[0][4], plain[1][0], plain[1][1]), (7, 8, -1))
        expensive = replace(day, (costlier(base[0], 20),), row, "reverse")
        self.assertEqual(sum(map(net, plain))-sum(map(net, expensive)), 800)
        day.q.close[7] = 200310
        cancelled = inspect(day, base, 100)
        self.assertEqual(cancelled["exit"], row["exit"])
        self.assertIsNone(cancelled["follow"])

    def test_no_shortcut_over_a_hole_or_prior_stop(self):
        day = sample()
        day.times[4:] += 1
        self.assertIsNone(signal(day, 1, 1, 100))
        day = sample()
        day.q.low[5] = 198000
        self.assertEqual(inspect(day, (order(day, 1, 1),), 100), {})

    def test_equal_travel_is_distance_control_only(self):
        day = sample()
        day.q.close[3] = 200420
        base = (order(day, 1, 1),)
        row = inspect(day, base, 100)
        self.assertFalse(row["direct"])
        self.assertIs(replace(day, base, row, "reverse"), base)
        self.assertEqual(replace(day, base, row, "distance")[0][4], 7)


if __name__ == "__main__":
    unittest.main()
