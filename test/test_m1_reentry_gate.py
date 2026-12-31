import unittest

import numpy as np

from strategies.m1_accounts import INITIAL
from strategies.m1_market import prefix
from strategies.m1_reentry_gate import Reentries, decision, recovery, signals
from strategies.m1_reentry_gate_review import outside_state, realized, timeout_highs
from test_m1_intraday_wave import day_with


def example():
    day = day_with([0, 100, 100, 90, 70, 110, 70, 70, 70], start=355, n=11)
    day.q.op[1], day.q.low[1] = 320000, 319980
    return day


class ReentryGateTest(unittest.TestCase):
    def test_closed_profit_resets_and_excludes_tail(self):
        accounts = [("a", "d", "failed_timeout", 50, 2), ("e", "f", "pending", 20, 1)]
        fills = [dict(entry=i, exit=j, balance=INITIAL+b, pnl=p)
                 for i, j, b, p in [("a", "b", 90, 90), ("c", "d", 50, -40), ("e", "f", 20, 20)]]
        self.assertEqual(timeout_highs(accounts, fills),
                         [dict(start="a", end="d", net=50, highest_closed=90)])
        self.assertIsNone(timeout_highs(accounts, fills[:-1]))
        fills[-1]["balance"] += 50
        self.assertIsNone(timeout_highs(accounts, fills))

    def test_outside_profile_uses_all_equal_best_intervals(self):
        zone = dict(lower=100, upper=110, width=5)
        for prices, side, expected in [([110], 1, "single"), ([110, 111], 1, "overlap"),
                                       ([110, 114], 1, "separate"), ([95, 99], -1, "separate"),
                                       ([95, 99], 1, "opposite"), ([110, 120], 1, "unclear"),
                                       ([110, 111, 119, 120], 1, "unclear")]:
            self.assertEqual(outside_state(np.array(prices), zone, side), expected)

    def test_executable_close_short_uses_ask_and_exact_touch_qualifies(self):
        day = example()
        day.q.spread[4] = 31
        self.assertEqual(recovery(day, 4, 5, -1, 320100), ("below", None))
        day.q.spread[4] = 30
        self.assertEqual(recovery(day, 4, 5, -1, 320100), ("recovered", 5))
        self.assertEqual(recovery(day, 4, 5, 1, 320070), ("recovered", 5))

    def test_first_recovery_counts_even_if_price_later_reverses(self):
        day = example()
        self.assertEqual(recovery(day, 4, 7, 1, 320096), ("recovered", 6))
        self.assertEqual(recovery(prefix(day, 5), 4, 5, 1, 320096), ("below", None))

    def test_no_restriction_without_prior_protection_or_on_opposite_side(self):
        prev, t = (1, 1, 320030, 318400, 4), dict(boundary=36, at=4)
        self.assertIsNone(decision(example(), prev, 5, (1, 5, 3), None, "cancel"))
        self.assertIsNone(decision(example(), prev, 5, (-1, 5, 3), t, "reclaim"))
        self.assertIsNone(decision(example(), prev, 5, (1, 5, 3), dict(t, at=6), "cancel"))
        self.assertIsNone(decision(example(), prev, 4, (1, 5, 3), t, "cancel"))

    def test_gap_resets_both_rules(self):
        day = example()
        day.times[5:] += 12
        for mode in ("cancel", "reclaim"):
            row = decision(day, (1, 1, 320030, 318400, 4), 6, (1, 5, 4),
                           dict(boundary=36, at=4), mode)
            self.assertEqual(row["status"], "gap")
            self.assertFalse(row["reject"])

    def test_cancel_uses_original_break_close_and_not_the_return(self):
        day = example()
        args = day, (1, 1, 320030, 318400, 4), 6
        trigger = dict(boundary=36, at=4)
        self.assertTrue(decision(*args, (1, 5, 4), trigger, "cancel")["reject"])
        self.assertFalse(decision(*args, (1, 5, 5), trigger, "cancel")["reject"])
        self.assertFalse(decision(*args, (1, 5, 4), trigger, "reclaim")["reject"])

    def test_veto_reopens_later_signal_and_keeps_defensive_order(self):
        day = example()
        path = {1: (1, 5, 1), 5: (1, 5, 3), 6: (1, 5, 6)}
        builder = Reentries()
        for gate in ("cancel", "reclaim"):
            full, guard, info = builder.controlled(day, (), path, "solo_weave_"+gate, 0)
            self.assertEqual([t[0] for t in full], [1, 6])
            self.assertEqual([t[0] for t in guard], [5])
            self.assertTrue(info["checks"][day.q.stamps[5]]["reject"])
            self.assertEqual(info["checks"][day.q.stamps[5]]["level"], 320096)
            waived = builder.controlled(day, (), path, "solo_weave_"+gate, 0, allow=5)
            self.assertEqual([t[0] for t in waived[0]], [1, 5])

    def test_two_rejections_do_not_erase_the_previous_boundary(self):
        day = example()
        day.q.close[5] = 320060
        path = {1: (1, 5, 1), 5: (1, 5, 5), 6: (1, 5, 6)}
        full, _, info = Reentries().controlled(day, (), path, "solo_first_reclaim", 0)
        self.assertEqual(len(full), 1)
        self.assertEqual([v["reject"] for v in info["checks"].values()], [True, True])

    def test_active_only_if_exit_is_real_and_did_not_reach_target(self):
        day = example()
        i, k = day.q.stamps[1], day.q.stamps[5]
        path = {1: (1, 5, 1), 5: (1, 5, 5)}
        builder = Reentries()
        _, _, details = builder.controlled(day, (), path, "solo_first_reclaim", 0)
        info = dict(protection=builder.evidence(), plans={"solo_first_reclaim": details})
        order = dict(entry=i, exit=day.q.stamps[4], price=320030, side=1, ounces=20,
                     balance=10000200, pnl=200)
        args = day, info, "solo_first_reclaim", 0
        self.assertIn(k, realized(*args, {i: order}))
        self.assertEqual(realized(*args, {}), {})
        self.assertEqual(realized(*args, {i: dict(order, balance=10999900)}), {})

    def test_extra_cost_can_prevent_exit_at_source(self):
        day = example()
        path = {1: (1, 5, 1), 5: (1, 5, 3)}
        planner = Reentries((0, 20, 40))
        normal = planner.controlled(day, (), path, "solo_weave_cancel", 0)
        higher = planner.controlled(day, (), path, "solo_weave_cancel", 40)
        self.assertEqual(normal[0][0][4], 4)
        self.assertEqual(higher[0][0][4], day.cutoff)
        self.assertEqual(higher[2]["checks"], {})

    def test_use_each_break_once(self):
        paths = signals(dict(a=dict(first=5, weave=9, side=-1, band=dict(width=10)),
                             b=dict(first=12, side=1, band=dict(width=20))))
        self.assertEqual(paths["weave_cancel"], {9: (-1, 10, 5)})
        self.assertEqual(paths["first_reclaim"][12], (1, 20, 12))
        self.assertNotIn("first_cancel", paths)


if __name__ == "__main__":
    unittest.main()
