import unittest
from datetime import datetime, timedelta

from strategies.m1_large_move import compare, counts, features, forecast, outcome, past
from strategies.m1_market import prefix, session


def sample(missing=None):
    start = datetime.fromisoformat("2026-12-22T02:00:00+00:00")
    return session([[(start+timedelta(minutes=i)).isoformat(), 2000, 2000, 2000, 2000, 1, 20]
                    for i in range(241) if i != missing])


class LargeMoveTest(unittest.TestCase):
    def test_past_and_utc_median_ignore_the_next_open(self):
        day = sample()
        day.q.high[:50] += 11
        day.q.high[50:60] += 10
        day.q.high[60] += 10000
        snapshot = past(day, 3)
        self.assertEqual(snapshot, past(prefix(day, 60), 3))
        self.assertEqual(snapshot, ((11, 11, 11, 11, 11, 10), 11, 0))
        ref = [(10,)*6]*10+[(11,)*6]*10
        self.assertTrue(features(snapshot, ref)["broad"])
        self.assertEqual(features(snapshot, [(11,)*6]*20)["active"], 0)

    def test_same_bar_adverse_touch_and_bid_close_target(self):
        day = sample()
        day.q.high[60] += 400
        self.assertFalse(outcome(day, 3, 100)["reach"])
        day.q.close[60] += 400
        day.q.low[60] -= 100
        result = outcome(day, 3, 100)
        self.assertTrue(result["reach"])
        self.assertEqual(result["side"], 0)
        day.q.low[60] += 1
        self.assertEqual(outcome(day, 3, 100)["side"], 1)

    def test_shorts_and_pullback_from_completed_close(self):
        day = sample()
        day.q.low[63] = day.q.close[63] = 199800
        day.q.low[64] = day.q.close[64] = 199600
        result = outcome(day, 3, 100)
        self.assertEqual((result["side"], result["first_unit"], result["minute"]), (-1, 4, 5))
        self.assertFalse(result["shallow"])
        day.q.op[64] = day.q.high[64] = 199800
        self.assertTrue(outcome(day, 3, 100)["shallow"])

    def test_history_and_horizon_gaps_are_distinct(self):
        self.assertIsNone(past(sample(5), 3))
        day = sample(90)
        self.assertIsNotNone(past(day, 3))
        self.assertIsNone(outcome(day, 3, 100))
        day = sample()
        day.q.close[240] += 400
        self.assertFalse(outcome(day, 3, 100)["reach"])
        self.assertIsNone(outcome(day._replace(cutoff=239), 3, 100))

    def test_unknown_and_unmatched_windows(self):
        def row(hour, broad, side):
            future = None if side is None else dict(side=side, reach=bool(side), shallow=False)
            return dict(date="2020-01-02", hour=hour, width=130, unit=100, broad=broad, future=future)
        rows = [row(3, True, 1), row(3, False, -1), row(3, False, 0),
                row(3, True, None), row(6, True, 1)]
        self.assertEqual(counts(rows)["unknown"], 1)
        self.assertEqual(compare(rows), dict(n=1, actual=1, expected=0.5))

    def test_forecast_excludes_current_year_and_unresolved_windows(self):
        def row(date, side):
            return dict(date=date, hour=3, unit=100, width=120, broad=True,
                        future=None if side is None else dict(side=side))
        training = [row("2019-01-01", 1), row("2019-01-02", None)]
        rows = [row("2020-01-01", 0), row("2020-04-01", 0), row("2021-02-01", 1)]
        scores = forecast(training, rows)
        self.assertEqual(scores["2020"], [1, 1, 1])
        self.assertEqual(rows[0]["forecast"], rows[1]["forecast"])
        self.assertAlmostEqual(rows[2]["forecast"][0], 1/3)
