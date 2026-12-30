import unittest
from unittest.mock import patch

import numpy as np

from strategies.m1_execution import cut, net, order
from strategies.m1_hold_exit import MODES, decisions, planner
from strategies.m1_hold_reachable import chain, dates_for, outcome, suffix
from strategies.m1_hold_space import budget
from strategies.m1_hold_value import FULL, decide, extension, first_turn, forecast, observe
from strategies.m1_market import Day, QuoteBlock


def example():
    date = "2026-01-05"
    stamps = [f"{date}T07:{i:02d}:00+00:00" for i in range(9)]
    prices = np.array([200000, 200100, 200080, 200000, 199950, 199970, 199990, 199960, 199950])
    opens = np.r_[prices[0], prices[:-1]]
    q = QuoteBlock(stamps, opens, np.maximum(opens, prices), np.minimum(opens, prices),
                   prices, np.full(len(prices), 20))
    return Day(date, q, np.arange(420, 429), 8, stamps[-1])


class HoldValueTests(unittest.TestCase):
    def test_peak_from_bid_and_mirrored_fall(self):
        self.assertEqual(first_turn([90], [0], 100, 1, 10), ("turn", 0, -1))
        self.assertEqual(first_turn([110], [0], 100, -1, 10), ("turn", 0, -1))
        for side in (1, -1):
            close = [100+side*x for x in (20, 20, 11, 10, -50)]
            self.assertEqual(first_turn(close, range(5), 100, side, 10), ("turn", 3, 0))
            self.assertEqual(first_turn(close, [0, 1, 2, 5, 6], 100, side, 10), ("gap", 3, 0))

    def test_preexisting_stop_is_obeyed(self):
        day = example()
        day.q.low[3] = 198800
        trade = order(day, 1, 1)
        self.assertEqual(trade[4], 3)
        self.assertEqual(decide(day, trade, 100, [], 0)["status"], "none")

    def test_open_and_intrabar_exits_not_confused(self):
        day = example()
        day.q.low[4] = 198800
        trade = order(day, 1, 1)
        self.assertEqual(extension(trade, 4), "changed")
        self.assertEqual(extension(cut(trade, 4), 4), "same_open")
        day.q.op[4] = 198700
        self.assertEqual(extension(order(day, 1, 1), 4), "open_stop")

    def test_same_close_inputs_distinct_futures(self):
        day = example()
        av = [np.full(9, 3990000), np.full(9, 4010000)]
        tr = order(day, 1, 1)
        before = decide(day, tr, 100, av, .5)
        self.assertEqual(before["bar"], day.q.stamps[3])
        self.assertEqual((before["features"]["h1"], before["features"]["h4"]), (1, -1))
        day.q.close[4:] = 210000
        after = decide(day, order(day, 1, 1), 100, av, .5)
        self.assertEqual(before, after)

    def test_cancel_only_dependent_orders(self):
        day = example()
        av = [np.full(9, 4000000)]*2
        first = cut(order(day, 1, 1), 5)
        second = order(day, 6, -1)
        rows, bounds = observe(day, (first, second), 100, av, 0)
        r = rows[0]
        self.assertEqual(r["labels"]["order"], (net(first)-net(cut(first, 4)))/100)
        self.assertEqual(r["labels"]["day"], (net(first)-net(cut(first, 4))+net(second))/100)
        self.assertGreaterEqual(bounds["best"], net(cut(first, 4)))
        r["predictions"]["day"] = {"full": -1}
        info = {}
        plans = planner(decisions(rows))(day, (first, second), info, MODES)
        self.assertEqual(info["cancelled"], [day.q.stamps[6]])
        self.assertEqual(len(plans["hold"]), 1)
        self.assertEqual(plans["hold"][0][4], 4)
        self.assertEqual(len(plans["base"]), 2)

    def test_annual_fit_never_reads_test_labels(self):
        rows = [dict(bar=str(year), features=dict.fromkeys(FULL, .1), labels=dict(day=2, order=1))
                for year in (2017, 2018, 2019)]
        v = forecast(rows)
        rows[1]["labels"]["day"] = -1000
        w = forecast(rows)
        self.assertEqual(v[2018], w[2018])
        self.assertEqual(rows[0]["predictions"]["day"], {})
        self.assertAlmostEqual(rows[1]["predictions"]["day"]["full"], 2.)
        self.assertNotEqual(v[2019], w[2019])

    def test_optimistic_bound_and_calendar(self):
        limits = suffix([dict(best=-50, peak=20), dict(best=100, peak=200)])
        self.assertEqual(limits, [150, 200, 0])
        days = ["2026-01-05", "2026-01-06", "2026-01-18", "2026-01-19"]
        start = "2026-01-05T09:00:00+00:00"
        self.assertEqual(dates_for(start, days), days[1:3])
        self.assertEqual(outcome(start, days[1:3], limits, None)["steps"], 0)

    def test_delayed_pass_can_change_subsequent_start(self):
        dates = ["2026-01-01", "2026-01-05", "2026-01-08", "2026-01-20"]
        daily = {d: dict(best=10, peak=20) for d in dates}

        def paths(start, active, bounds, market, *, all_days):
            wins = []
            if start[:10] == dates[0]:
                wins = [(dates[1]+"T10:00:00+00:00", []),
                        (dates[2]+"T10:00:00+00:00", ["exit"])]
            if start[:10] == dates[2]:
                self.assertNotIn(dates[2], active)
                wins.append((dates[3]+"T10:00:00+00:00", []))
            return dict(wins=wins, miss=[])

        with patch("strategies.m1_hold_reachable.outcome", side_effect=paths):
            result = chain(dates[0], daily, daily, None)
        self.assertEqual([d[:10] for d in result["wins"]], dates[2:])
        self.assertEqual(result["signals"], ("exit",))

    def test_optional_leg_cannot_share_an_execution_minute(self):
        day = example()
        first = cut(order(day, 1, 1), 5)
        later = order(day, 5, -1)
        self.assertIsNone(budget([first], [later]))
        self.assertLess(net(first), 0)
        self.assertEqual(budget([], [first])["best"], 0)
        self.assertEqual(budget([first], [])["best"], net(first))
        self.assertGreater(budget([first], [])["peak"], 0)
