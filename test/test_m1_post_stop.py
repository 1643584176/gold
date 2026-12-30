import unittest
from datetime import datetime, timedelta

from strategies.m1_execution import cut, order
from strategies.m1_market import prefix, session
from strategies.m1_post_stop import describe, fixed_entry, recovered, response, stats, stopped


def sample(missing=()):
    start = datetime.fromisoformat("2026-12-22T20:40:00+00:00")
    return session([[(start+timedelta(minutes=i)).isoformat(), 2000, 2001, 1999, 2000, 1, 20]
                    for i in range(51) if i not in missing])


class PostStopTest(unittest.TestCase):
    def test_actual_stop_vs_scheduled_open(self):
        day = sample()
        day.q.low[3] = 198900
        tr = order(day, 1, 1)
        self.assertEqual(tr[4], 3)
        self.assertTrue(stopped(day, tr))
        self.assertFalse(stopped(day, cut(tr, 3)))
        self.assertFalse(stopped(day, order(day, 1, -1)))

    def test_recovery_uses_next_close_and_short_ask(self):
        day = sample()
        day.q.close[3] = 198000
        day.q.spread[4] = 45
        view = prefix(day, 5)
        self.assertTrue(recovered(view, 3, 1, 200000))
        self.assertTrue(recovered(view, 3, -1, 200045))
        self.assertFalse(recovered(view, 3, -1, 200044))
        self.assertFalse(recovered(view, 3, 1, 200001))

    def test_deadline_precedes_intrabar_stop_and_reentry(self):
        day = sample()
        day.q.low[18] = 198000
        trade = response(day, 3, 1)
        self.assertEqual((trade[0], trade[4], trade[5]), (5, 18, 200000))
        self.assertFalse(describe(day, trade, 20)["conflict"])
        self.assertTrue(describe(day, trade, 18)["conflict"])
        self.assertEqual(fixed_entry(day, 3, 1, 32)[0], 35)
        day.q.low[17] = 198000
        self.assertEqual(response(day, 3, 1)[4], 17)

    def test_wall_clock_gap_and_cutoff(self):
        day = sample(missing=(10, 18, 19))
        trade = response(day, 3, -1)
        self.assertEqual(day.times[trade[4]]-day.times[3], 17)
        self.assertEqual(describe(day, trade, None)["missing"], 3)
        self.assertEqual(response(day, day.cutoff-3, 1)[4], day.cutoff)
        self.assertIsNone(response(day, day.cutoff-2, -1))
        self.assertIsNone(response(sample(missing=range(5, 18)), 3, 1))

    def test_aggregate_repeated_stops_by_date(self):
        rows = [dict(date=d, base_net=-150, retry=dict(net=100, gross=1300, missing=0))
                for d in (1, 1, 2, 3, 4, 5, 6)]
        result = stats(rows, "retry")
        self.assertEqual((result["days"], result["rescued"], result["ex_top5"]), (6, 1, 100))
        self.assertEqual(result["extra8"], 700-7*800)
