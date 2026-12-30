import unittest
from copy import deepcopy

from strategies.m1_execution import net, order
from strategies.m1_market import prefix, session
from strategies.m1_retry_hold import forecast, inspect, signal


def sample():
    return session([[f"2024-06-03T07:0{i}:00+00:00", p, p, p, p, 1, 20]
                    for i, p in enumerate([2000, 2000, 1998, 1998, 2002, 2001, 2003, 2000])])


class RetryHoldTest(unittest.TestCase):
    def test_prefix_first_touch_and_stop_priority(self):
        day = sample()
        args = 3, 1, 199830, 199500, 200220, 6800, 100
        r = signal(day, *args)
        self.assertEqual(r, signal(prefix(day, 5), *args))
        self.assertEqual((r["status"], r["marked"], r["margin"]), ("same", 6800, 0))
        day.times[4:] += 1
        self.assertEqual(signal(day, *args)["status"], "gap")
        day.q.high[3] = 200200
        self.assertEqual(signal(day, *args)["status"], "earlier")
        day.q.low[4] = 199500
        self.assertIsNone(signal(day, *args))

    def test_short_uses_current_spread_for_mark(self):
        day = sample()
        args = 1, -1, 199990, 200500, 199750, 2800, 100
        self.assertEqual(signal(day, *args)["bar"], 2)
        day.q.spread[2] += 1
        self.assertEqual(signal(day, *args)["bar"], 3)
        day.q.high[2] = 200480
        self.assertIsNone(signal(day, *args))

    def test_open_before_stop_in_same_minute_and_cancel_third(self):
        day = sample()._replace(cutoff=7)
        day.q.low[5] = 199500
        day.times[5:] += 2
        first = order(day, 1, 1, distance=100)
        second = order(day, 3, 1, distance=300)
        third = order(day, 6, 1, distance=100)
        r = dict(retry=day.q.stamps[3], stop=second[3], second=net(second),
                 rest=net(second)+net(third), loss=-net(first), unit=100,
                 wall=200250, marked_cover=day.q.stamps[4], second_cover=False, cover=False)
        info, seq = inspect(day, (first, second, third), r)
        self.assertTrue(info["same_open"] and info["next_gap"])
        self.assertFalse(info["identical"])
        self.assertEqual(len(seq), 2)
        self.assertEqual(info["bank"], 4800)
        self.assertEqual(info["rest"], net(second)+net(third)-4800)

    def test_same_year_outcomes_do_not_enter_model(self):
        rows = [dict(date=f"{year}-01-0{i+1}", basic=[1., i], full=[1., i, -i],
                     cover=i > 1, second=i*100, rest=i*200)
                for year in (2019, 2020) for i in range(4)]
        self.assertEqual(forecast(rows)["2020"]["n"], 4)
        saved = deepcopy(rows[-1]["predictions"])
        rows[4].update(cover=True, second=100000, rest=500000)
        forecast(rows)
        self.assertEqual(saved, rows[-1]["predictions"])
