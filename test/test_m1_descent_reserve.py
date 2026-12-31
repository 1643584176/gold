import unittest

from strategies.m1_descent_reserve import DEFENSIVE_BALANCE, Schedule, price_context, projected_loss
from strategies.m1_execution import net, order
from strategies.m1_intraday_descent import entries, freeze
from test_m1_intraday_descent import example
from test_m1_intraday_wave import day_with


class ReserveTest(unittest.TestCase):
    def test_boundary_restores_displaced_regular_order_and_cost_changes_gate(self):
        day = day_with([0])
        first = order(day, 310, -1)
        s = Schedule(day, (first,))
        cash = DEFENSIVE_BALANCE+projected_loss(day, 1, 0)
        for balance, cost, allowed in ((cash, 0, False), (cash+1, 0, True), (cash+1, 20, False)):
            trades, extras, blocked, key = s.select((1,), balance, cost)
            self.assertEqual(bool(extras), allowed)
            self.assertEqual(bool(blocked), not allowed)
            self.assertEqual([t[0] for t in trades], [1, 311] if allowed else [310])
            if not allowed:
                self.assertEqual(trades[0][2:4], (first[2]-cost, first[3]))
                self.assertEqual(key, ((), cost))

    def test_loss_before_next_signal_changes_available_cash(self):
        day = day_with([0])
        day.q.low[312] = 318000
        first = order(day, 310, 1)
        s = Schedule(day, (first,))
        loss = projected_loss(day, 315, 0)
        cash = DEFENSIVE_BALANCE+loss+20000
        trades, extras, blocked, _ = s.select((315,), cash, 0)
        self.assertEqual(blocked, [[day.q.stamps[315], cash+net(first), loss]])
        self.assertFalse(extras)
        self.assertEqual(len(trades), 1)

    def test_skipping_one_extra_allows_another_before_original(self):
        day = day_with([0])
        day.q.spread[0] = 200
        s = Schedule(day, (order(day, 310, -1),))
        cash = DEFENSIVE_BALANCE+projected_loss(day, 2, 0)+1
        trades, extras, blocked, _ = s.select((1, 2), cash, 0)
        self.assertEqual([t[0] for t in trades], [2, 311])
        self.assertEqual(extras, {day.q.stamps[2]})
        self.assertEqual([b[0] for b in blocked], [day.q.stamps[1]])

    def test_projected_loss_does_not_read_the_fill_bar(self):
        day = day_with([0])
        day.q.op[1:] += 9000
        day.q.spread[1:] += 300
        day.q.close[1:] += 9000
        self.assertEqual(projected_loss(day, 1, 40), 20*(1600+20+40+40))

    def test_peak_distance_at_recovery_and_exact_friction_boundary(self):
        for price, room, through in ((770, (17,), ()), (1140, (), ()), (1350, (), (17,))):
            day = example([420, price, 1400, 60])
            row = freeze(day)[0][0]
            _, hit = entries(day, row)
            day.q.op[17] = 324000
            self.assertEqual(price_context(day, {"x": dict(row, hit=hit)}),
                             dict(median=(17,), room=room, through=through))


if __name__ == "__main__":
    unittest.main()
