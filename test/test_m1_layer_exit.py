import unittest

from strategies.m1_execution import cut, order
from strategies.m1_layer_exit import follow, shorten
from strategies.m1_market import prefix
from test_m1_intraday_wave import day_with


class LayerExitTest(unittest.TestCase):
    def test_reclaim_ends_both_observations_before_any_later_break(self):
        day = day_with([0, -10, 0, -200])
        self.assertEqual(follow(day, 2, 320000), dict(end="reclaimed", back=2))
        day.times[3:] += 1
        self.assertEqual(follow(day, 2, 320000), dict(end="gap"))

    def test_independent_retest_and_further_break_use_only_later_closed_bars(self):
        day = day_with([0, -20, -15, -40, -42, 100])
        self.assertEqual(follow(prefix(day, 3), 2, 320000), dict(retest=3, either=3, end="pending"))
        self.assertEqual(follow(day, 2, 320000),
                         dict(retest=3, either=3, extended=5, end="confirmed"))

    def test_cancelled_early_exit_cannot_rearm_on_a_later_conflict(self):
        day = day_with([0])
        base = (order(day, 310, 1),)
        events = [(312, -1), (315, -1)]
        waits = {312: {"end": "reclaimed"}, 315: {"either": 316}}
        trades, changes = shorten(day, base, events, "either", waits)
        self.assertFalse(changes)
        self.assertEqual(trades[0][4], day.cutoff)

    def test_prior_close_selects_favorable_or_unfavorable_entry_context(self):
        day = day_with([0])
        day.q.close[311:314] += 200
        base = (order(day, 310, 1),)
        events = [(310, -1), (311, 1), (312, -1), (315, -1)]
        for mode, end in (("ahead", 312), ("behind", 315), ("opposed", 312),
                          ("recovered", day.cutoff), ("failed", 312)):
            trades, _ = shorten(day, base, events, mode)
            self.assertEqual(trades[0][4], end)

    def test_first_close_cancels_only_stop_dependent_entries(self):
        day = day_with([0])
        day.q.low[320] -= 2000
        early = cut(order(day, 20, 1), 150)
        first = order(day, 310, 1)
        retry = order(day, 330, -1)
        paths, changes = shorten(day, (early, first, retry), [(42, -1), (315, -1)], "failed")
        self.assertEqual([t[4] for t in paths], [42, 315])
        self.assertEqual(len(changes), 2)
        paths, _ = shorten(day, (early, first, retry), [(42, -1)], "failed")
        self.assertEqual([t[4] for t in paths], [42, 320, day.cutoff])

    def test_opening_gap_or_time_exit_wins_but_later_intrabar_stop_does_not(self):
        day = day_with([0])
        day.q.low[320] -= 2000
        event = [(320, -1)]
        t = order(day, 310, 1)
        trades, change = shorten(day, (t,), event, "opposed")
        self.assertTrue(change)
        self.assertEqual(trades[0][5], day.q.op[320])
        self.assertFalse(shorten(day, (cut(t, 320),), event, "opposed")[1])
        day.q.op[320] -= 2000
        t = order(day, 310, 1)
        self.assertFalse(shorten(day, (t,), event, "opposed")[1])

    def test_mirrored_trade_uses_closed_price_and_ask_exit(self):
        day = day_with([0])
        day.q.close[313] -= 300
        day.q.spread[313] = 51
        base = (order(day, 310, -1),)
        trades, changes = shorten(day, base, [(314, 1)], "ahead")
        self.assertEqual(trades[0][5], day.q.op[314]+51)
        self.assertTrue(changes[day.q.stamps[310]]["ahead"])
        self.assertFalse(shorten(day, base, [(314, 1)], "failed")[1])


if __name__ == "__main__":
    unittest.main()
