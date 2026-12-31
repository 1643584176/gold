import unittest

from strategies.m1_shift_independent import schedule
from test_m1_intraday_wave import day_with


class IndependentTest(unittest.TestCase):
    def test_no_signal_stays_flat_in_all_account_states(self):
        day = day_with([0])
        self.assertEqual(schedule(day, [], set()), ())
        self.assertEqual(schedule(day, [], set(), regular=True), ())
        self.assertEqual(schedule(day, [1], set(), regular=True), ())

    def test_regular_only_reconsiders_signal_blocked_by_optional_order(self):
        day = day_with([0])
        events = [10, 310, 320]
        self.assertEqual([t[0] for t in schedule(day, events, {310})], [10])
        reduced = schedule(day, events, {310}, regular=True)
        self.assertEqual([t[:2] for t in reduced], [(310, -1)])

    def test_same_stop_and_entry_with_and_without_trailing(self):
        day = day_with([0, 0, 1000, 30, 0])
        normal = schedule(day, [1, 4, 6], set())
        hold = schedule(day, [1, 4, 6], set(), hold=True)
        self.assertEqual(normal[0][:4], hold[0][:4])
        self.assertEqual(normal[0][4], 4)
        self.assertEqual(normal[1][0], 6)
        self.assertEqual(len(hold), 1)
        self.assertEqual(hold[0][4], day.cutoff)

    def test_no_execution_in_gap_or_at_liquidation(self):
        day = day_with([0])
        day.times[12:] += 1
        self.assertIsNone(schedule(day, [12], set()))
        self.assertIsNone(schedule(day, [day.cutoff], set()))


if __name__ == "__main__":
    unittest.main()
