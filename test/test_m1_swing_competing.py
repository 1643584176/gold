from types import SimpleNamespace
import unittest

import numpy as np

from strategies.m1_competing_trade import MODES, placement, planner
from strategies.m1_swing_competing import (
    CAUSES, FULL, available, forecast, multinomial, observe, performance, resolve, softmax,
)
from strategies.m1_swing_coverage import daily_orders


class CompetingRiskTests(unittest.TestCase):
    def setUp(self):
        self.op = np.full(6, 10000)
        self.close = np.array([10000, 10100, 10200, 10400, 9900, 9900])
        self.times = np.arange(6)

    def finish(self, order=6, limit=5):
        return resolve(self.op, self.close, self.times, 1, 1, 100, order, limit)

    def test_adjusted_plan_is_the_execution_plan(self):
        base = [["a", "c", 1, 0, 0]]
        adjusted = [["b", "e", -1, 0, 0, 1]]
        self.assertIs(daily_orders({"base": base}), base)
        self.assertIs(daily_orders({"base": base, "both": adjusted}), adjusted)

    def test_first_passage_requires_unoccupied_exit(self):
        self.assertEqual(self.finish(), ("target", 4))
        for i in (2, 3, 4):
            self.assertEqual(self.finish(order=i), ("original", i))
        self.assertEqual(self.finish(order=5), ("target", 4))
        self.assertEqual(self.finish(limit=4), ("target", 4))
        self.assertEqual(self.finish(limit=3), ("cutoff", 3))
        self.assertEqual(resolve(20000-self.op, 20000-self.close, self.times, 1,
                                 -1, 100, 6, 5), self.finish())

    def test_gap_before_entry_of_next_order_or_exit(self):
        self.times[4:] += 1
        self.assertEqual(self.finish(order=4), ("gap", 3))
        self.times[3] += 1
        self.assertEqual(self.finish(order=3), ("gap", 2))

    def test_reversal_from_best_close_and_priority(self):
        self.close[2] = 10000
        self.assertEqual(self.finish(), ("reversal", 3))
        self.assertEqual(self.finish(order=3), ("original", 3))
        self.assertEqual(self.finish(order=4), ("reversal", 3))
        self.times[3:] += 2
        self.assertEqual(self.finish(order=3), ("reversal", 2))

    def test_position_state_ignores_future_orders(self):
        orders = [(1, 2, -1), (4, 5, 1)]
        self.assertEqual([available(orders, i) for i in range(7)],
                         [0, None, None, -1, None, None, 1])
        self.assertEqual(available(orders[:1], 3), available(orders, 3))

    def test_future_outcome_does_not_change_features(self):
        stamps = [f"2020-01-02T00:0{i}:00+00:00" for i in range(6)]
        q = SimpleNamespace(stamps=stamps, op=self.op, close=self.close)
        day = SimpleNamespace(q=q, times=self.times, cutoff=4)
        frozen = [dict(bar=stamps[1], side=1, features={})]
        averages = [np.full(6, 200000)]*2
        a, = observe(day, [], frozen, 100, .2, averages)
        b, = observe(day, [(stamps[3], stamps[4], -1)], frozen, 100, .2, averages)
        self.assertEqual((a["cause"], b["cause"]), ("target", "original"))
        self.assertEqual(a["features"], b["features"])
        self.assertEqual(a["features"]["h1"], 1)

    def test_joint_probabilities_and_unpenalized_intercepts(self):
        y = np.eye(5)[np.repeat(np.arange(5), [2, 3, 4, 5, 6])]
        x = np.column_stack((np.ones(len(y)), np.linspace(-1., 1., len(y))))
        beta = multinomial(x, y)
        p = softmax(x, beta)
        np.testing.assert_allclose(p.sum(axis=1), 1.)
        np.testing.assert_allclose(p.sum(axis=0), y.sum(axis=0), atol=1e-7)
        np.testing.assert_allclose((p-y).T[:-1]@x[:, 1]+20*beta[:, 1], 0, atol=1e-7)
        self.assertIsNone(multinomial(x, np.zeros_like(y)))

    def trade_day(self):
        q = SimpleNamespace(stamps=list("abcdef"), op=self.op, close=self.close,
                            high=np.maximum(self.op, self.close), low=np.minimum(self.op, self.close),
                            spread=np.full(6, 20))
        return SimpleNamespace(q=q, times=self.times, cutoff=5, date="one")

    def test_target_exit_pending_before_next_intrabar_stop(self):
        day = self.trade_day()
        day.q.low[4] = 9900
        trade, reason = placement(day, 1, 1, 100)
        self.assertEqual((reason, trade[4], trade[5]), ("target", 4, 10000))
        day.q.low[3] = 9900
        trade, reason = placement(day, 1, 1, 100)
        self.assertEqual((reason, trade[4], trade[5]), ("stop", 3, 9950))

    def test_reversal_and_original_conflict(self):
        day = self.trade_day()
        day.q.close[3] = 10100
        r = dict(tick="b", signal="a", side=1, unit=100)
        run = planner({"one": r})
        info = {}
        result = run(day, [(4, 1, 1, 1, 5)], info, MODES)
        self.assertEqual((info["why"], info["exit"], info["removed"]), ("reversal", "e", ["e"]))
        self.assertEqual(len(result["competing"]), 1)
        self.assertIsNone(run(day, [(1, 1, 1, 1, 5)], {}, MODES))

    def test_liquidation_and_invalid_stop(self):
        day = self.trade_day()
        day.cutoff = 3
        trade, reason = placement(day, 1, 1, 100)
        self.assertEqual((reason, trade[4]), ("cutoff", 3))
        day.q.op[1] = 9950
        self.assertIsNone(placement(day, 1, 1, 100))

    def test_future_year_does_not_change_previous_thresholds(self):
        rows = [dict(bar=f"{year}-01-{i+1:02d}", cause=CAUSES[i % 5],
                     features=dict.fromkeys(FULL, i/10), predictions={"complete": {}},
                     selected={}) for year in (2019, 2020, 2021) for i in range(10)]
        train = forecast(rows)
        before = [r["predictions"]["complete"].copy() for r in rows[10:20]]
        for r in rows[10:]:
            r["cause"] = "original"
        other = forecast(rows)
        self.assertEqual(train[2020], other[2020])
        self.assertEqual(before, [r["predictions"]["complete"] for r in rows[10:20]])
        self.assertEqual(performance(rows[10:], "competing")["ranking"]["n"], 2)
