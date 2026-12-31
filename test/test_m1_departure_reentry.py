import unittest

from strategies.m1_departure_reentry import active, retest, schedule
from strategies.m1_execution import net, order
from strategies.m1_market import prefix
from test_m1_intraday_wave import day_with


BAND = dict(lower=319900, upper=320100)


def trial(day, outcome="reverse", at=5, side=1):
    return dict(side=side, band=BAND, signal=day.q.stamps[2], outcome=outcome, back=3, at=at)


class ReentryTest(unittest.TestCase):
    def test_must_recover_inside_on_a_close_before_leaving(self):
        day = day_with([0, 0, -250, 120, 100, -100, 99, 100, -101], start=360)
        args = 3, BAND, 1, set(), 1
        self.assertEqual(retest(prefix(day, 5), *args), ("pending", None, None))
        self.assertEqual(retest(prefix(day, 6), *args), ("pending", 5, None))
        self.assertEqual(retest(prefix(day, 8), *args), ("restore", 5, 8))
        self.assertEqual(retest(day, *args), ("restore", 5, 8))
        self.assertEqual(retest(day, 3, BAND, -1, set(), 1), ("reverse", 5, 8))

    def test_new_signal_or_regular_open_cancels_before_reentry(self):
        day = day_with([0, 0, -120, 0, -130, 150])
        for starts, regular in (({5}, 10), (set(), 5)):
            self.assertEqual(retest(day, 3, BAND, 1, starts, regular), ("cancel", 3, 5))
        self.assertEqual(retest(day, 3, BAND, 1, {4}, 10), ("cancel", None, 4))
        day.times[5:] += 1
        self.assertEqual(retest(day, 3, BAND, 1, set(), 10), ("gap", 3, 5))

    def test_close_and_next_entry_cannot_share_an_open(self):
        day = day_with([0, 0, -120, 0, -130, -170], start=360)
        day.q.spread[4] = 57
        original = order(day, 1, 1)
        args = day, (original,), {3: -1}, {3: trial(day)}
        for mode in ("close", "restore", "reverse", "either"):
            trades, info = schedule(*args, mode)
            self.assertEqual(trades[0][4], 3)
            self.assertEqual(len(trades), 2 if mode in ("reverse", "either") else 1)
            self.assertEqual(info["actions"][day.q.stamps[3]]["close_net"], net(trades[0]))
            if len(trades) == 2:
                self.assertEqual(trades[1][:4], order(day, 5, -1)[:4])
                self.assertEqual(trades[1][0], 5)
        self.assertIsNone(schedule(day, (original,), {}, {3: trial(day, at=3)}, "either"))

    def test_early_cut_keeps_independent_regular_order_and_kills_dependent_retry(self):
        day = day_with([0, 0, -120, 0, -130, -170], start=355)
        early = order(day, 1, 1)
        regular = order(day, 8, 1)
        retry = order(day, 25, 1)
        trades, info = schedule(day, (early, regular, retry), {}, {
            3: trial(day, "cancel", 8), 11: trial(day, "cutoff", None)}, "plain_close")
        self.assertEqual([(t[0], t[4]) for t in trades], [(1, 3), (8, 11)])
        self.assertEqual(info["cancelled"], [day.q.stamps[25]])

    def test_omit_first_conflict_does_not_activate_second_one_on_same_position(self):
        day = day_with([0, 0, -120, -150, -150], start=360)
        original = order(day, 1, 1)
        trials = {3: trial(day), 4: trial(day, at=6)}
        trades, info = schedule(day, (original,), {3: -1, 4: -1}, trials, "either",
                                omit=day.q.stamps[3])
        self.assertEqual(len(trades), 1)
        self.assertEqual(trades[0][4], original[4])
        self.assertFalse(info["actions"])

    def test_opening_gap_stop_has_priority_over_exit(self):
        day = day_with([0, 0, -120, -1800, -1700], start=360)
        tr = order(day, 1, 1)
        self.assertEqual(tr[4], 3)
        self.assertFalse(active(tr, 3, 1))
        result, details = schedule(day, (tr,), {3: -1}, {3: trial(day)}, "either")
        self.assertFalse(details["actions"])
        self.assertEqual(len(result), 1)
        self.assertEqual(result[0][5], day.q.op[3])

    def test_cost_gate_uses_closed_mark_not_actual_next_fill(self):
        day = day_with([0, 0, 67, -800, -900], start=360)
        original = order(day, 1, 1)
        args = day, (original,), {3: -1}, {3: trial(day)}
        self.assertEqual(original[7][1], 140)
        self.assertFalse(schedule(*args, "underwater")[1]["actions"])
        self.assertTrue(schedule(*args, "profitable")[1]["actions"])
        row = schedule(*args, "underwater", cost=20)[1]["actions"][day.q.stamps[3]]
        self.assertEqual(row["mark"], -260)
        self.assertFalse(schedule(*args, "profitable", cost=40)[1]["actions"])

    def test_optional_trade_does_not_become_an_original(self):
        day = day_with([0, 0, 0, -120, -140, -120], start=360)
        seq, info = schedule(day, (order(day, 1, 1),), {3: -1, 6: 1},
                             {3: trial(day), 6: trial(day, at=8, side=-1)}, "either")
        self.assertEqual([t[0] for t in seq], [1, 5])
        self.assertEqual(list(info["actions"]), [day.q.stamps[3]])


if __name__ == "__main__":
    unittest.main()
