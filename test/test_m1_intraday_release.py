import unittest

from strategies.m1_execution import cut, order
from strategies.m1_intraday_priority import first_conflict, priority as switch
from strategies.m1_intraday_release import build, differences, giveback, tracked
from strategies.m1_intraday_vacancy import delayed, priority, window
from strategies.m1_market import prefix
from test_m1_intraday_wave import day_with


class ReleaseTest(unittest.TestCase):
    def test_same_anchored_stop_and_closed_bar_only(self):
        d = day_with([0]*310 + [1300, 1200, 400, 500])
        first = order(d, 310, 1, distance=2400)
        self.assertIsNone(giveback(prefix(d, 312), 310, 1))
        self.assertEqual(giveback(prefix(d, 313), 310, 1), 313)
        self.assertEqual(tracked(d, first)[:6], (*first[:4], 313, 320500))
        d.q.low[312] = first[3]-1
        hit = order(d, 310, 1, distance=2400)
        self.assertEqual(tracked(d, hit)[:6], hit[:6])

    def test_add_only_when_actually_flat(self):
        d = day_with([0]*310 + [1300, 1200, 400, 500])
        first = order(d, 310, 1)
        events = [(i, "expand", 1) for i in (310, 313, 315)]
        paths, guard, info = build(d, (first,), events)
        self.assertEqual([t[0] for t in paths["hold_add"]], [310])
        self.assertEqual([t[0] for t in paths["track_add"]], [310, 315])
        self.assertEqual(guard["track_add"][0][4], 313)
        self.assertEqual(info["new_slots"], [d.q.stamps[315]])

    def test_difference_uses_all_days_including_zero(self):
        x = differences({i: dict(a=0, b=v) for i, v in enumerate([-7, 0, 1, 2, 3, 4, 5])}, "a", "b")
        self.assertEqual((x["n"], x["unchanged"], x["total"], x["without_five"]), (7, 1, 8, -7))

    def test_switch_waits_and_drops_dependent_retries(self):
        d = day_with([0]*310 + [100, 900, 850])
        first = cut(order(d, 310, -1), 340)
        events = [(311, "expand", 1), (312, "expand", 1)]
        self.assertEqual(first_conflict(d, first, events), (312, 1))
        paths, event = switch(d, (first, order(d, 350, 1)), events)
        self.assertTrue(event["replaced"])
        self.assertFalse(event["confirmed"])
        self.assertEqual(paths["exit"][0][4], 312)
        self.assertEqual(len(paths["confirm"]), 1)
        self.assertEqual([t[0] for t in paths["switch"]], [310, 313])
        d.q.close[312] = 320910
        d.q.high[312] = 320930
        self.assertTrue(switch(d, (first,), events)[1]["confirmed"])

    def test_no_competing_exit_after_recovery(self):
        d = day_with([0]*310 + [1100, 200])
        first = order(d, 310, -1)
        self.assertIsNone(first_conflict(d, first, [(312, "expand", 1)]))


class VacancyTest(unittest.TestCase):
    def test_delayed_from_instruction_only_and_original_deadline(self):
        d = day_with([0])
        early = order(d, 5, 1, distance=700)
        later = delayed(d, early[:4])
        self.assertEqual((later[0], later[3], d.times[later[4]]), (6, early[3], 345))
        self.assertIsNone(delayed(d, order(d, 284, 1)[:4]))
        d.times[6:] += 1
        self.assertIsNone(delayed(d, early[:4]))

    def test_original_has_priority_including_ties(self):
        d = day_with([0])
        t = order(d, 310, -1, distance=920)
        seq, info = priority(d, (t,), [1, 310, 311], True)
        self.assertEqual([(x[0], x[4]) for x in seq], [(1, 310), (311, d.cutoff)])
        self.assertEqual(seq[1][3], t[3])
        self.assertEqual(info["postponed"], [d.q.stamps[310]])
        for entries, full in (([310], True), ([1, 311], False)):
            only, detail = priority(d, (t,), entries, full)
            self.assertEqual(only[0][:6], t[:6])
            self.assertFalse(detail["added"])

    def test_stopped_during_wait_cancels_retries(self):
        d = day_with([0])
        d.q.high[310] = 321700
        first = order(d, 310, -1)
        seq, info = priority(d, (first, order(d, 352, 1)), [1], True)
        self.assertEqual(info["lost"], [d.q.stamps[310]])
        self.assertEqual([(t[0], t[4]) for t in seq], [(1, 310)])

    def test_scheduled_exit_precedes_same_minute_stop(self):
        d = day_with([0])
        d.q.low[312] = d.q.low[343] = 318000
        first = order(d, 310, 1)
        again = order(d, 350, 1)
        result, info = window(d, (first, again), [312, 314, 343, 349, 360])
        self.assertEqual(info["added"], [d.q.stamps[314]])
        self.assertEqual(result[1][4:6], (343, int(d.q.op[343])))
        self.assertEqual(result[2][:6], again[:6])
