import unittest
from datetime import datetime, timedelta
from unittest.mock import patch

from strategies.m1_accounts import TARGET
from strategies.m1_execution import cut, diagnostic, net, order
from strategies.m1_idle_swing import run
from strategies.m1_market import session
from strategies.m1_morning_giveback import MODES, alternatives, protect
from strategies.m1_recover31 import Audit, PragueRisk


def sample(side=1, missing=None):
    start = datetime.fromisoformat("2026-12-22T05:37:00+00:00")
    day = session([[(start+timedelta(minutes=i)).isoformat(), 2000, 2001, 1999, 2000, 1, 20]
                   for i in range(30) if i != missing])
    q = day.q
    q.close[1] += side*1120  # Exact 1R after fees.
    q.close[2] += side*590   # Exact 0.5R.
    q.op[3] += side*400
    q.high[:] = q.high.clip(min=q.close).clip(min=q.op)
    q.low[:] = q.low.clip(max=q.close).clip(max=q.op)
    return day._replace(cutoff=len(day.times)-1)


def plan(day, side=1):
    first = order(day, 1, side)
    end = int(day.times.searchsorted(345))
    return (cut(first, end) if first[4] >= end else first, order(day, 24, 1))


class MorningTest(unittest.TestCase):
    def test_exact_thresholds_and_first_available_open_after_gap(self):
        for side in (1, -1):
            day = sample(side, 3)
            base = plan(day, side)
            info = {}
            plans = alternatives(day, base, info, MODES)
            self.assertIs(plans["base"], base)
            self.assertEqual(plans["omit"], base[1:])
            early, main = plans["giveback"]
            self.assertIs(main, base[1])
            self.assertEqual(day.times[early[4]], 341)
            self.assertEqual(net(early), 6800)
            self.assertEqual(info["costs"][0]["risk"], 21200)
            self.assertIs(plans["giveback", 20], base)

    def test_short_uses_close_ask_and_prior_spread_for_open(self):
        day = sample(-1)
        day.q.spread[2] = 50
        self.assertEqual(net(protect(day, plan(day, -1)[0], 0, {})), 6200)
        day.q.spread[1] = 21
        first = plan(day, -1)[0]
        self.assertIs(protect(day, first, 0, {}), first)

    def test_stop_before_signal_and_intrabar_stop_after_open_exit(self):
        day = sample()
        day.q.low[3] = 198000
        tr = plan(day)[0]
        self.assertEqual(net(tr), -21200)
        self.assertEqual(net(protect(day, tr, 0, {})), 6800)
        day.q.low[2] = 198000
        tr = plan(day)[0]
        self.assertIs(protect(day, tr, 0, {}), tr)

    def test_no_lookahead_past_scheduled_exit(self):
        day = sample()
        day.q.close[2:8] = 201000
        first = plan(day)[0]
        self.assertIs(protect(day, first, 0, {}), first)
        main = plan(day)[1:]
        self.assertTrue(all(seq is main for seq in alternatives(day, main, {}, MODES).values()))

    def test_account_target_has_priority_and_stops_further_trading(self):
        day = sample()
        # Reaching the target at the first close places an exit at the second open.
        day.q.op[2] = day.q.high[2] = 201120
        base = plan(day)
        audit = Audit(day.date)
        plans = alternatives(day, base, {}, MODES)
        risk = PragueRisk(balance=TARGET-21200)
        risk.audit, risk.date = audit, None
        audit.book.risk = risk
        self.assertTrue(audit.step(day, base, plans["giveback"], day.q.stamps[1]))
        self.assertEqual(audit.fills[day.date]["exit"], day.q.stamps[2])
        self.assertEqual(risk.trades, 1)
        self.assertTrue(audit.book.finishing)

    def test_cost_changes_decision_and_is_charged_only_once(self):
        day = sample()
        base = plan(day)
        row = {"base": [list(t) for t in diagnostic(day, base)]}
        with patch("strategies.m1_idle_swing.save", side_effect=lambda name, data: data):
            books = run([(day, row)], choices=MODES, offsets=(0,), planner=alternatives, start=day.date)
        pnl = {m: v[-1][day.date] for m, v in books.items()}
        self.assertEqual(pnl["giveback-0-0"], 6800+net(base[1]))
        self.assertEqual(pnl["omit-0-0"], net(base[1]))
        for c in (20, 40):
            self.assertEqual(pnl[f"giveback-0-{c}"], sum(map(net, base))-40*c)
