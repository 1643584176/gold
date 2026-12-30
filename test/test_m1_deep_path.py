import unittest
from types import SimpleNamespace
from unittest.mock import Mock

from strategies.m1_accounts import TARGET, PathBook
from strategies.m1_deep_path import State, choice, difference, step, target_check
from strategies.m1_market import parse_start


class DeepPathTest(unittest.TestCase):
    def test_signal_is_not_the_next_open_settlement(self):
        day = SimpleNamespace(q=SimpleNamespace(stamps=list("abcdef")))
        trade = (1, 1, 10000, 9800, 4, 10100, [0, 10000, 10025, 10030, 10100], [100, 400, 900])
        check = target_check(day, [trade], TARGET-400)
        self.assertEqual((check["close"], check["exit"], check["remaining"]), ("c", "d", 0))
        self.assertEqual(check["settled"], TARGET-400)

    def test_same_minute_stop_reduces_next_trade_headroom(self):
        day = SimpleNamespace(q=SimpleNamespace(stamps=list("abcdef")))
        stop = (1, -1, 10000, 10010, 1, 10010, [], [])
        trade = (2, 1, 10000, 9800, 4, 10100, [], [400, 900])
        check = target_check(day, [stop, trade], TARGET-400)
        self.assertEqual((check["close"], check["remaining"]), ("d", 300))
        self.assertNotIn("exit", check)

    def test_only_swap_requested_plan(self):
        dates = ("2025-12-31", "2026-01-01", "2026-01-02")
        for kind, expected in (("inject", ["base", "deep", "base"]),
                               ("restore", ["deep", "base", "deep"]),
                               ("prefix", ["deep", "deep", "base"])):
            self.assertEqual([choice(kind, dates[1], d) for d in dates], expected)

    def test_guard_and_micro_override_the_plan_until_timeout(self):
        plans = {m: (object(),) for m in ("base", "deep", "guard")}
        for micro, age, policy, plan in ((True, 1, "micro", "base"),
                                        (False, 1, "guard", "guard"),
                                        (True, 15, "normal", "deep"),
                                        (False, 15, "normal", "deep")):
            day = SimpleNamespace(date=f"2026-01-{age:02}")
            book = PathBook(parse_start("2026-01-01"))
            book.risk.balance -= 200000
            book.finishing = micro
            book.step = Mock(return_value=True)
            state = step(book, day, parse_start(day.date), "deep", plans, {})
            self.assertIs(book.step.call_args.args[2], plans[plan])
            self.assertEqual(state.policy, policy)

    def test_early_target_is_not_a_pass_and_later_cash_includes_tail(self):
        a = State("a", 10000000, 1, "normal", 100, 1, "early", "t1")
        b = State("a", 10000100, 3, "micro", -2, 1, "pass", "t2")
        c = State("c", 10000000, 0, "normal", 15, 1, "", "")
        before = dict(x=a, y=b, z=c)
        after = dict(x=a._replace(pnl=70, result="", target=""),
                     y=b._replace(policy="normal", result="", target="", pnl=8),
                     z=c._replace(start="a", policy="guard", pnl=-5))
        diff = difference(before, after, "x")
        self.assertEqual((diff["first_state"], diff["first_policy"], diff["first_start"]),
                         ("x", "y", "z"))
        self.assertEqual((diff["passes"], diff["guards"], diff["micros"]), (-1, 1, -1))
        self.assertEqual((diff["direct"], diff["later"], diff["net"]), (-30, -10, -40))
        self.assertEqual(diff["first_other_cash"], "y")
        self.assertEqual(difference(after, before, "x")["net"], 40)

    def test_blocked_change_keeps_evidence_but_no_divergence(self):
        path = dict(x=State("a", 9800000, 2, "guard", 0, 1, "", ""))
        diff = difference(path, path, "x")
        self.assertIsNone(diff["first_state"])
        self.assertEqual(diff["net"], 0)
        self.assertIn("x", diff["records"])
