import unittest

import numpy as np

from strategies.m1_execution import order
from strategies.m1_prior_excursion import band
from strategies.m1_profit_zone import Density, Routes, protect, signals, trigger_for
from strategies.m1_profit_zone_review import effects, verify
from test_m1_intraday_wave import day_with


class ProfitZoneTest(unittest.TestCase):
    def test_online_envelope_matches_every_exhaustive_prefix(self):
        rng = np.random.default_rng(762)
        for width in (1, 4, 11, 41, 500):
            for values in (rng.integers(-25, 26, 125), np.arange(85), -np.arange(100)):
                hist = Density(width)
                for n, value in enumerate(values, start=1):
                    actual = hist.add(int(value))
                    expected = band(values[:n], width)
                    self.assertEqual(actual, expected and expected["lower"])

    def test_disjoint_ties_cannot_activate_a_guard(self):
        d = Density(5)
        self.assertEqual([d.add(v) for v in (12, 12, 40, 40, 40)], [None, 8, 8, None, 36])

    def test_first_zone_and_later_zones_have_distinct_floors(self):
        marks = [10, 10, 40, 40, 40, 30, 6, 5]
        out = protect(marks, list(range(9)), 0, 5)
        self.assertEqual(out["fixed", 0]["at"], 8)
        self.assertEqual(out["moving", 0]["at"], 6)
        self.assertEqual(out["moving", 0]["moves"], 1)
        self.assertEqual(out["fixed", 20]["armed"], 4)
        self.assertEqual(out["fixed", 20]["at"], 6)
        self.assertNotIn(("fixed", 40), out)

    def test_touching_zero_after_costs_is_not_profitable(self):
        self.assertNotIn(("fixed", 20), protect([24, 24, 10], [0, 1, 2, 3], 0, 5))
        self.assertIn(("fixed", 20), protect([25, 25, 10], [0, 1, 2, 3], 0, 5))

    def test_hold_if_first_zone_overlaps_cost_band(self):
        marks = [8, 8, 40, 40, 40, 1, 40, 40, 0]
        out = protect(marks, list(range(10)), 0, 5)
        self.assertIsNone(trigger_for("apart", 5, 0, out))
        self.assertEqual(trigger_for("apart", 5, 20, out)["at"], 6)
        exact = protect([9, 9, 1], list(range(4)), 0, 5)
        self.assertEqual(trigger_for("apart", 5, 0, exact)["boundary"], 5)

    def test_gap_voids_prior_state_and_cancels_pending_open(self):
        marks = [10, 10, 1, -8, 100, 100, 60]
        out = protect(marks, [0, 1, 2, 5, 6, 7, 8, 9], 0, 5)
        self.assertEqual((out["fixed", 0]["armed"], out["fixed", 0]["at"]), (5, 7))
        self.assertEqual(protect([10, 10, 1], [0, 1, 2, 4], 0, 5), {})

    def test_closed_bar_trigger_fills_at_next_open_for_either_side(self):
        for side in (1, -1):
            day = day_with([0, 0, 0, 0, 0], n=7)
            k = 1
            tr = order(day, k, side)
            ask = 0 if side > 0 else 20
            day.q.close[k:k+3] = tr[2]+side*np.array([40, 40, 34])-ask
            day.q.high[k:k+3] = day.q.close[k:k+3]+20
            day.q.low[k:k+3] = day.q.close[k:k+3]-20
            day.q.op[4] = 320025
            routes = Routes((0, 20, 40))
            args = dict(inputs={k: (side, 5)}, rule="fixed")
            closed = routes.execute(day, k, None, cost=0, **args)
            self.assertEqual((closed[4], closed[5]), (4, 320025+ask))
            self.assertEqual(routes.execute(day, k, None, cost=20, **args)[4], day.cutoff)
            self.assertEqual(verify(day, dict(protection=routes.evidence())), 1)

    def test_stop_wins_if_hit_before_the_close_can_trigger(self):
        day = day_with([0, 100, 100, 0, 0], n=7)
        day.q.low[3] = 300000
        tr = order(day, 1, 1)
        result = Routes().execute(day, 1, None, inputs={1: (1, 5)}, rule="moving", cost=0)
        self.assertEqual(tr[:6], result[:6])
        self.assertEqual(result[4], 3)

    def test_every_variant_uses_the_original_scale_even_when_delayed(self):
        values = {"a": dict(first=4, weave=11, side=-1, band=dict(width=382)),
                  "b": dict(first=18, side=1, band=dict(width=591))}
        paths = signals(values)
        self.assertEqual(paths["weave_moving"], {11: (-1, 382)})
        self.assertEqual(paths["first"], paths["first_apart"])
        self.assertEqual(paths["first_fixed"][18], (1, 591))

    def test_matched_exits_and_later_entries_remain_separate(self):
        def trade(end, amount):
            return dict(side=1, price=123, stop=100, ounces=20, exit=end, pnl=amount)
        old = dict(a=trade("10", 450), b=trade("25", -300), c=trade("32", 50))
        new = dict(a=trade("08", 250), b=trade("19", 400), d=trade("59", -10))
        change = effects(old, new, dict(a="08", b="19"), 445)
        self.assertEqual((change["saved"], change["forgone"], change["remainder"]), (700, -200, 5))
        new["a"]["stop"] += 1
        self.assertIsNone(effects(old, new, {}, 0))


if __name__ == "__main__":
    unittest.main()
