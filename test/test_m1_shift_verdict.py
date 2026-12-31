import unittest

from strategies.m1_market import prefix
from strategies.m1_shift_verdict import decision, execute, hold
from test_m1_intraday_wave import day_with


class VerdictTest(unittest.TestCase):
    def test_waiting_control_prices_the_later_open_and_sets_a_fresh_stop(self):
        day = day_with([0, 900, 1000, 40, 0])
        day.q.op[1:3] = day.q.close[:2]
        day.q.low[1:3] = day.q.op[1:3]-20
        first = execute(day, 1, 1, evidence={1: (1, "agree", 2)}, rule="extend")
        delayed = hold(day, 2, 1, directions={2: 1})
        self.assertEqual((first[0], first[2], first[4]), (1, 320030, day.cutoff))
        self.assertEqual((delayed[0], delayed[2], delayed[4]), (2, 320930, day.cutoff))
        self.assertGreater(delayed[3], first[3])

    def test_only_closed_prices_matter_and_replacement_has_precedence(self):
        day = day_with([100, 0, -1, 300])
        row = dict(floor=320000, ceiling2=640400, side=1)
        self.assertEqual(decision(day, 1, row, set()), ("opposed", 3))
        self.assertEqual(decision(day, 1, row, {2}), ("replaced", 3))
        self.assertEqual(decision(prefix(day, 3), 1, row, {2}), ("replaced", 3))
        day.times[3:] += 1
        self.assertEqual(decision(day, 1, row, {2}), ("gap", None))

    def test_early_trade_cannot_be_revived_by_confirmation_after_exit(self):
        day = day_with([0, 1200, 10, 200, 1500])
        for at, expected in ((5, 3), (2, day.cutoff)):
            t = execute(day, 1, 1, evidence={1: (1, "agree", at)}, rule="extend")
            self.assertEqual(t[4], expected)
            self.assertEqual(t[3], 318400)
        day.q.low[1] = 318000
        t = execute(day, 1, 1, evidence={1: (1, "agree", 2)}, rule="extend")
        self.assertEqual(t[4], 1)

    def test_replacement_and_opposition_can_be_managed_independently(self):
        day = day_with([0])
        cases = (("withdraw", "opposed", 4), ("withdraw", "replaced", day.cutoff),
                 ("replace", "opposed", day.cutoff), ("replace", "replaced", 4),
                 ("cancel", "opposed", 4), ("cancel", "replaced", 4))
        for policy, status, end in cases:
            t = execute(day, 1, 1, evidence={1: (-1, status, 4)}, rule=policy)
            self.assertEqual(t[:2], (1, -1))
            self.assertEqual(t[4], end)


if __name__ == "__main__":
    unittest.main()
