import unittest
from datetime import datetime, timedelta

from strategies.m1_box_reentry import compare, paired, tails
from strategies.m1_execution import order
from strategies.m1_market import session


def sample():
    start = datetime.fromisoformat("2026-12-22T18:00:00+00:00")
    day = session([[(start+timedelta(minutes=i)).isoformat(), 2000, 2001, 1999, 2000, 1, 20]
                   for i in range(211)])
    day.q.low[130] = 198000
    first = order(day, 125, 1)
    ref = {"base": [[day.q.stamps[125], day.q.stamps[130]]]}
    return day, first, ref


class BoxReentryTest(unittest.TestCase):
    def test_opposed_close_uses_next_open_after_thirty_complete_bars(self):
        day, first, ref = sample()
        day.q.close[161] = 199900
        day.q.close[162] = day.q.low[162] = 199800
        second = order(day, 163, 1)
        result = compare(day, ref, (first, second))
        self.assertEqual(result["group"], "opposed")
        plans = result["plans"]
        self.assertEqual(plans["fixed"][0]["entry"], day.q.stamps[162])
        self.assertEqual(plans["same"][0]["entry"], day.q.stamps[163])
        self.assertEqual(plans["follow"][0]["entry"], day.q.stamps[163])
        self.assertEqual((plans["same"][0]["side"], plans["follow"][0]["side"]), (1, -1))
        self.assertEqual(plans["always"][0]["entry"], day.q.stamps[167])

    def test_no_breakout_keeps_zero_and_fixed_order(self):
        day, first, ref = sample()
        result = compare(day, ref, (first,))
        self.assertEqual(result["group"], "none")
        self.assertEqual(result["plans"]["same"], [])
        self.assertEqual(len(result["plans"]["fixed"]), 1)
        self.assertEqual(paired([result], "same", "fixed", 1)["days"], 1)

    def test_sprint_requires_retest_only_after_first_breakout(self):
        day, _, ref = sample()
        day.q.op[120] = day.q.low[120] = 199600
        day.q.close[161] = day.q.high[161] = 200200
        first = order(day, 125, 1)
        result = compare(day, ref, (first, order(day, 166, 1)))
        self.assertEqual(result["group"], "aligned")
        self.assertEqual(result["plans"]["retest"], result["plans"]["always"])
        self.assertEqual(result["plans"]["same"][0]["entry"], day.q.stamps[162])

    def test_third_trade_depends_on_replacement_stop(self):
        day, first, _ = sample()
        day.q.op[0] = 200500
        day.q.low[170] = 198000
        day.q.close[186] = day.q.high[186] = 200200
        longer = tails(day, first, order(day, 162, 1))
        shorter = tails(day, first, order(day, 162, -1))
        self.assertEqual(longer[1][0], 187)
        self.assertEqual(len(shorter), 1)

    def test_paired_costs_and_extreme_dates(self):
        rows = [dict(plans=dict(a=[dict(net=x, entry=1)], b=[dict(net=100, entry=1)]))
                for x in (90, 200, 300, 400, 500, 600)]
        rows.append(dict(plans=dict(a=[], b=[dict(net=100, entry=1)])))
        result = paired(rows, "a", "b", 1)
        self.assertEqual(result["delta_ex_top5"], -110)
        self.assertEqual(result["delta8"], result["delta"]+800)
        self.assertEqual(result["skip_delta"], -100)
