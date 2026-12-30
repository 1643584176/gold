import unittest
from copy import deepcopy

from strategies.m1_market import prefix, session
from strategies.m1_retry_path import state, turn
from strategies.m1_retry_scores import actual, errors, forecast, matched


def sample():
    return session([[f"2024-06-03T07:0{i}:00+00:00", p, p, p, p, 1, 30]
                    for i, p in enumerate([2000, 2000, 1998, 1997, 1998, 1997.8, 2005, 2006])])


class RetryTest(unittest.TestCase):
    def test_only_completed_post_stop_path_and_spread_at_signal(self):
        day = sample()
        args = 1, 2, 6, 1, 200130, 199600, 100
        row = state(prefix(day, 6), *args)
        self.assertEqual(row, state(day, *args))
        self.assertEqual(row["group"], "open")
        self.assertEqual((row["wall_distance"], row["stop_distance"]), (320, 180))
        self.assertEqual(row["move"]["extreme"], day.q.stamps[3])
        self.assertTrue(row["move"]["confirmed"])
        self.assertEqual(row["move"]["giveback"], 20)
        day.q.high[6] += 10000
        self.assertEqual(state(day, *args), row)

    def test_short_stop_distance_and_mirror_touch_before_stop(self):
        day = sample()
        args = 1, 2, 6, -1, 199600, 200130, 100
        row = state(day, *args)
        self.assertEqual((row["wall_distance"], row["stop_distance"]), (180, 320))
        day.q.low[1] = 199600
        self.assertEqual(state(day, *args)["prior_touch"], day.q.stamps[1])

    def test_known_touch_not_erased_by_later_gap(self):
        day = sample()
        args = 1, 2, 6, 1, 200130, 199600, 100
        day.times[3:] += 2
        day.q.high[3] = 200100
        self.assertEqual(state(day, *args)["group"], "gap")
        day.q.high[2] = 200100
        self.assertEqual(state(day, *args)["group"], "touched")

    def test_new_low_resets_progress_and_drawdown_is_not_final_giveback(self):
        moves = [0, 120, -10, 120, 10, 140, 110]
        result = turn(moves, 1, 100)
        self.assertEqual(result, turn([-v for v in moves], -1, 100))
        self.assertEqual((result["start"], result["progress"], result["peak"]), (2, 120, 150))
        self.assertEqual((result["drawdown"], result["giveback"], result["turns"]), (110, 30, 3))
        self.assertFalse(turn([0, 99], 1, 100)["confirmed"])
        self.assertEqual(turn([100, 90], 1, 100)["efficiency"], 0)

    def test_year_folds_do_not_use_later_outcomes_or_drop_unresolved_cash(self):
        rows = [dict(date=f"{year}-01-0{i+1}", unit=100, side=1, move=turn([0, i*50], 1, 100),
                     wall_distance=100, stop_distance=200, cause=c, second=i*100, rest=i*200,
                     second_cover=i == 2, cover=i > 1)
                for year in (2019, 2020) for i, c in enumerate(["stop", "wall", "cutoff", "gap"])]
        fit = forecast(rows)
        self.assertEqual(fit[2020]["race"]["n"], 3)
        self.assertEqual(fit[2020]["rest"]["n"], 4)
        self.assertEqual(errors(rows[4:], "wall", False)["n"], 3)
        self.assertEqual(matched(rows[4:], "cover")["support"], [2, 2, 0, 2])
        before = deepcopy(rows[-1]["predictions"])
        rows[4].update(cover=True, rest=1000000, cause="wall")
        forecast(rows)
        self.assertEqual(before, rows[-1]["predictions"])
        self.assertAlmostEqual(sum(before["race"]["path"]), 1.)

    def test_real_ledger_can_stop_after_first_trade(self):
        r = dict(date="2020-01-02", first_entry="2020-01-02T06:05", stopped="2020-01-02T07:00",
                 loss=100, retry="2020-01-02T08:00", side=1, stop=123, rest=200)
        first = dict(entry=r["first_entry"], exit=r["stopped"], pnl=-100, ounces=20)
        retry = dict(entry=r["retry"], side=1, stop=123, pnl=90, ounces=20)
        self.assertEqual(actual([r], [first]), {})
        self.assertFalse(actual([r], [first, retry])[r["date"]]["cover"])
        self.assertEqual(r["rest"], 200)
        retry["stop"] += 1
        self.assertIsNone(actual([r], [first, retry]))
