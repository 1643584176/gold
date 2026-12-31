import unittest
from datetime import date, timedelta

import numpy as np

from strategies.gbpusd_ftmo import Phase, metrics, replay
from strategies.gbpusd_m1 import Fill, crossings, execute, plans
from strategies.gbpusd_pullback import pullbacks
from strategies.m1_accounts import INITIAL
from strategies.m1_market import QuoteBlock


START = date(2025, 1, 6)


def trade(day, pnl, low=None):
    stamp = day.isoformat()
    return Fill(stamp+"T11:00:00+00:00", stamp+"T12:00:00+00:00", 1,
                120000, 120010, "cutoff", pnl, max(pnl, 0),
                min(0, pnl) if low is None else low, 0, ())


def quotes():
    stamps = [f"2025-07-02T18:5{i}:00+00:00" for i in range(5)]
    return QuoteBlock(stamps, *(np.full(5, 120000) for _ in range(4)), np.full(5, 5))


class TestGBPUSD(unittest.TestCase):
    def test_price_sequence_and_gap(self):
        close = [119990, 120005, 120001, 120252, 120256, 120000]
        self.assertEqual(list(crossings(range(60, 66), close)), [(3, 120250, 1), (5, 120000, -1)])
        self.assertEqual(list(crossings([61, 62, 63, 65, 66, 67], close)), [])

    def test_confirmed_retracement_mirrored(self):
        for side in (-1, 1):
            close = [120000+side*v for v in [0, 260, 510, 270, 260, -90]]
            self.assertEqual(list(pullbacks(range(60, 65), close[:5])), [(4, 0, 2, side)])
            self.assertFalse(list(pullbacks(range(60, 64), close[:4])))

    def test_costs_and_only_known_spread(self):
        for side in (1, -1):
            q = quotes()
            q.spread[1] = 100
            q.high[4] += 2000
            q.low[4] -= 2000
            _, fill = execute(q, np.arange(5), 1, side, 4)
            self.assertEqual(fill.pnl, -2400)
            self.assertEqual(fill.low, -21200 if side < 0 else -2400)

    def test_stop_before_profit_and_gap(self):
        q = quotes()
        q.close[2] = q.high[2] = 120600
        q.low[2] = 119700
        i, fill = execute(q, np.arange(5), 1, 1, 4)
        self.assertEqual((i, fill.reason, fill.pnl), (2, "stop", -51200))
        q.op[2] = q.low[2] = 119500
        _, fill = execute(q, np.array([10, 11, 18, 19, 20]), 1, 1, 4)
        self.assertEqual((fill.fill, fill.pnl, len(fill.gaps)), (119499, -102400, 1))

    def test_exit_at_next_open_and_no_overlap(self):
        q = quotes()
        q.close[2] = q.high[2] = 120600
        q.op[3] = q.high[3] = 120510
        q.low[3] = 119000
        signals = [(0, {"test": 1}), (1, {"test": -1}), (3, {"test": 1})]
        orders = plans(q, np.arange(1136, 1141), signals, ("test",))
        self.assertEqual(len(orders["test"]), 1)
        self.assertEqual(orders["test"][0].fill, 120509)

    def test_both_phases_reset_and_require_four_days(self):
        days = [START + timedelta(days=i) for i in range(8)]
        seq = {d.isoformat(): [trade(d, 400000)] for d in days}
        rows, _, _ = replay(seq, START, days[-1]+timedelta(days=1))
        self.assertEqual([r["days"] for r in rows], [4, 4])
        self.assertEqual([r["balance"] for r in rows], [INITIAL+1600000]*2)
        self.assertEqual(metrics(rows, False)["passed"], 1)
        self.assertEqual(metrics(rows, False)["ended"], 1)
        rows, _, _ = replay(seq, START, days[5])
        self.assertEqual(metrics(rows, False)["ended"], 0)

    def test_float_loss_and_retirement_are_distinct(self):
        a = Phase(START, "challenge")
        self.assertEqual(a.step([trade(START, 100, -500001)], INITIAL, 0)[0], "breach")
        b = Phase(START, "challenge", balance=9120000)
        self.assertEqual(b.step([trade(START, -30000)], b.balance, 0)[0], "retired")
        c = Phase(START, "challenge", balance=9120000)
        self.assertEqual(c.step([trade(START, 200, -125000)], c.balance, 0)[0], "breach")

    def test_empty_days_and_tail(self):
        rows, _, _ = replay({}, START, START+timedelta(days=15), project=True)
        self.assertEqual([r["status"] for r in rows], ["timeout", "pending"])
        self.assertEqual(metrics(rows, True)["ended"], 1)

    def test_idle_is_an_optional_sensitivity(self):
        last = START+timedelta(days=31)
        rows, _, _ = replay({}, START, last)
        self.assertEqual(metrics(rows, False)["ended"], 0)
        rows, _, _ = replay({}, START, last, idle_limit=30)
        self.assertEqual(metrics(rows, False)["inactive"], 1)

    def test_midnight_loss_carries_into_new_trading_day(self):
        from dataclasses import replace
        day = START+timedelta(days=1)
        delayed = replace(trade(START, -260000), exit=day.isoformat()+"T00:00:00+00:00")
        seq = {START.isoformat(): [delayed], day.isoformat(): [trade(day, -250000)]}
        rows, _, daily = replay(seq, START, day+timedelta(days=1))
        self.assertEqual(rows[0]["status"], "breach")
        self.assertEqual(daily[day.isoformat()], -510000)

    def test_late_settlement_cannot_pass(self):
        from dataclasses import replace
        days = [START+timedelta(days=i) for i in (1, 2, 3, 13)]
        seq = {d.isoformat(): [trade(d, 260000)] for d in days}
        last = START+timedelta(days=14)
        seq[days[-1].isoformat()] = [replace(trade(days[-1], 260000),
                                             exit=last.isoformat()+"T00:00:00+00:00")]
        rows, _, _ = replay(seq, START, last+timedelta(days=1), project=True)
        self.assertEqual(rows[0]["status"], "timeout")
        self.assertTrue(rows[0]["late_settlement"])
        self.assertEqual(rows[1]["start"], last)
