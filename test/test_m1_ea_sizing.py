import unittest
from datetime import timedelta

import numpy as np

from strategies.m1_accounts import INITIAL
from strategies.m1_ea_layers import Leg, basket, build, flatten, grid, single, value_path
from strategies.m1_ea_opposite import opposite, reflected_grid
from strategies.m1_ea_sizing import Book, sizing
from strategies.m1_execution import order
from strategies.m1_feature_review import trend_without
from strategies.m1_market import Day, QuoteBlock, parse_start, prefix


def day_of(prices, side=1):
    date = "2026-09-04"
    times = np.arange(len(prices))+400
    stamps = [(parse_start(date)+timedelta(minutes=int(x))).isoformat() for x in times]
    p = 350000+side*np.array(prices)
    op = np.r_[p[0], p[:-1]]
    q = QuoteBlock(stamps, op, np.maximum(op, p), np.minimum(op, p), p, np.full_like(p, 20))
    return Day(date, q, times, len(times)-1, stamps[-1])


class DynamicExposure(unittest.TestCase):
    def test_reversed_grid_mirrors_from_signal_close_and_rebuilds_additions(self):
        for sign in (1, -1):
            day = day_of([650, 100, 90, -550, -600, 150, 500, 0], sign)
            spec = ("grid1", -sign, 1200)
            anchor, orders = reflected_grid(day, 1, spec, 350000)
            self.assertEqual(anchor, 350000+1300*sign)
            self.assertEqual(list(orders), [1, 2, 4])
            for k in orders:
                self.assertEqual(reflected_grid(prefix(day, k), 1, spec, 350000)[1][k], orders[k])
            full, guard = opposite(day, {1:spec}, "grid", 350000)
            self.assertEqual((full[0].reserve_units, guard[0].start), (5, 1))
            self.assertEqual({t.i for t in full[0].legs}, {1, 2, 4})
            self.assertEqual({t.side for t in full[0].legs}, {sign})
            self.assertEqual(full[0].stop, anchor-3600*sign+(20 if sign < 0 else 0))
            day.times[2:] += 1
            self.assertNotIn(2, reflected_grid(day, 1, spec, 350000)[1])

    def test_reverse_trend_uses_the_new_stop_and_pays_costs(self):
        day = day_of([0, 800, 1100, 900])
        events = {1:("break", 1, 600)}
        buy = build(day, events, "trend", 0)[0][0]
        sell = opposite(day, events, "trend", 0)[0][0]
        self.assertEqual((buy.legs[0].side, sell.legs[0].side), (1, -1))
        self.assertEqual((buy.end, sell.end), (2, 1))
        self.assertEqual((buy.legs[0].pnl(0), sell.legs[0].pnl(0)), (740, -660))

    def test_reverse_basket_adds_only_on_new_adverse_move(self):
        day = day_of([0, 300, 600, 900, 1200, 1500, 1600])
        events = {1:("fade", 1, 1500)}
        original = build(day, events, "basket", 0)[0][0]
        reverse = opposite(day, events, "basket", 0)[0][0]
        self.assertEqual(len(original.legs), 1)
        self.assertEqual([t.side for t in reverse.legs], [-1,-1,1,-1,-1,1,-1])
        self.assertEqual([t.weight for t in reverse.legs], [1,1,1,2,2,1,3])

    def test_percentage_and_minimum(self):
        self.assertEqual(sizing("trend200", INITIAL, 2060), 97)
        self.assertEqual(sizing("base100", INITIAL, 2060), 48)
        self.assertEqual(sizing("grid20", INITIAL, 21000), 0)
        self.assertEqual(sizing("basket10", INITIAL-1, 1), 9)
        self.assertEqual(sizing("basket10", INITIAL, 1), 10)

    def test_opposite_legs_do_not_hit_independent_extremes(self):
        day = day_of([0, 9000, -4000, 100, 0])
        positions = [(Leg(1, 1, 350030, 4, 350100), 10), (Leg(1, -1, 349990, 4, 350120), 10)]
        x = value_path(day, positions, 0)
        self.assertEqual((x.gross, x.net, x.cash, x.bottom), (20, 0, -1200, -1200))
        self.assertEqual(x.marks.tolist(), [-1200]*3)
        self.assertEqual(value_path(day, positions, 40).cash, -2000)

    def test_real_hedges_and_adverse_layers(self):
        for s in (-1, 1):
            day = day_of([0, -300, -600, -900, -1200, -1300, -1700, -1800], s)
            g = basket(day, 1, ("fade", s, 1500))
            path = value_path(day, g.exposure(10), 0)
            self.assertEqual((path.gross, path.net), (110, 70))
            self.assertEqual([a for t, a in path.legs if t.side == -s], [10, 10])
            earlier = value_path(day, flatten(day, path.legs, 2), 0)
            self.assertEqual((earlier.gross, earlier.net), (10, 10))
            self.assertEqual(earlier.cash, -3600)

    def test_grid_with_partial_ounces(self):
        day = day_of([-600, -1200, -1800, -1140, -540, 60, 0])
        events = {i: ("grid"+str(i), 1, 1200) for i in range(1, 4)}
        g = grid(day, 1, events[1], events, 350000, False)
        self.assertEqual(g.reserve_units, 5)
        for unit in (1, 5, 6, 20):
            legs = g.exposure(unit)
            self.assertEqual(sum(n for _, n in legs), 3*unit)
            self.assertEqual(value_path(day, legs, 0).gross, 3*unit)
            self.assertTrue(all(n > 0 for _, n in legs))

    def test_budget_blocks_before_risk_floor(self):
        day = day_of([0, 500, -100, 0])
        now = parse_start(day.date)
        b = Book(now, "base200", log=True)
        b.risk.balance = 9050000
        self.assertTrue(b.step(day, now, [single(order(day, 1, 1), "base")], {}))
        self.assertEqual(len(b.skipped), 1)
        self.assertEqual(b.log, [])

    def test_micro_after_early_target(self):
        day = day_of([0, 500, 500, 500])
        now = parse_start(day.date)
        b = Book(now, "base200", log=True)
        b.finishing = True
        b.opened.update(["2026-09-01", "2026-09-02", "2026-09-03"])
        b.risk.balance = 11000000
        self.assertTrue(b.step(day, now, [single(order(day, 1, 1), "base")], {}))
        self.assertEqual((b.log[0]["unit"], b.counts, b.accounts[0][2]), (1, [4], "target_reached"))


    def test_removing_one_module_promotes_the_next_same_minute(self):
        early, later = ("London", -1, 400), ("break", 1, 400)
        options = {1: (early, later), 3: (early,)}
        self.assertEqual(trend_without(options, "all"), {1: early, 3: early})
        self.assertEqual(trend_without(options, "London"), {1: later})

    def test_unfilled_signal_does_not_occupy_independent_slots(self):
        day = day_of([0, 10, 20, 11, 13, 21])
        now = parse_start(day.date)
        events = {1: ("break", 1, 30000), 2: ("swing", 1, 100), 3: ("wick", 1, 200)}
        full, reduced = build(day, events, "trend", 0)
        self.assertEqual(len(reduced), 1)
        b = Book(now, "trend20", log=True)
        self.assertTrue(b.step(day, now, full, {}))
        self.assertEqual(b.skipped, [day.q.stamps[1]])
        self.assertEqual([t["entry"] for t in b.log], [day.q.stamps[2]])
        dependent = tuple(single(order(day, k, 1, distance=d), "base")
                          for k, (_, _, d) in events.items())
        b = Book(now, "base20", log=True)
        self.assertTrue(b.step(day, now, dependent, {}))
        self.assertFalse(b.log)

    def test_basket_keeps_managing_after_quote_gap(self):
        for side in (1, -1):
            day = day_of([0, -300, 250, 100, -1800, 0], side)
            day.times[2:] += 4
            g = basket(day, 1, ("fade", side, 1500))
            self.assertEqual((len(g.legs), g.end), (1, 3))
            day = day_of([0, 250, 0, -1800, 0], side)
            day.times[2:] += 4
            self.assertEqual(basket(day, 1, ("fade", side, 1500)).end, 2)

    def test_target_filled_on_exit_open_prevents_another_trade(self):
        day = day_of([0, 0, 0, 0, 0, 0])
        day.q.op[2] += 200
        first = single(order(day, 1, 1), "base")
        first.legs = [Leg(1, 1, 350030, 2, 350200)]
        second = single(order(day, 3, 1), "base")
        now = parse_start(day.date)
        b = Book(now, "fixed", log=True)
        b.risk.balance = INITIAL+999000
        self.assertTrue(b.step(day, now, (first, second), {}))
        self.assertEqual((len(b.log), b.finishing), (1, True))


if __name__ == "__main__":
    unittest.main()
