import unittest
from itertools import product

import numpy as np

from strategies.m1_early_runner import Runner, extend
from strategies.m1_execution import cut, order
from strategies.m1_first_contest import Contest, confirm, contest, moves
from strategies.m1_market import Day, QuoteBlock, prefix
from strategies.m1_recent_budget import allocation
from strategies.m1_recent_capture import threshold
from strategies.m1_recent_replacement import FILTERS, choices, option, pick, profile


def day_of(prices, clock=0, variable=False):
    p = np.array(prices)
    stamps = [str(i) for i in range(len(p))]
    spread = np.full(len(p), 20)
    if variable:
        spread += 3*np.arange(len(p))
    q = QuoteBlock(stamps, p.copy(), p.copy(), p.copy(), p.copy(), spread)
    return Day("test", q, np.arange(len(p))+clock, len(p)-1, stamps[-1])


class ReplacementTest(unittest.TestCase):
    def test_all_pairs_even_when_best_is_a_loss(self):
        for prices in product((10000, 10080, 10200), repeat=4):
            d = day_of([9700, *prices], variable=True)
            for side, span in product((1, -1), (None, (1, 1), (2, 3), (4, 4))):
                result = pick(d, 1, 4, side, span)
                pairs = {}
                for k in range(1, 4):
                    for j in range(k+1, 5):
                        if span and (k > span[1] or j < span[0]):
                            continue
                        cost = 40+d.q.spread[k-1 if side > 0 else j-1]
                        pairs[str(k), str(j)] = 20*(side*(d.q.op[j]-d.q.op[k])-cost)
                self.assertEqual(result["net"], max(pairs.values()))
                self.assertEqual(result["net"], pairs[result["entry"], result["exit"]])

    def test_other_orders_still_occupy_both_endpoints(self):
        d = day_of([10_000, 10_000, 20_000, 11_000, 10_000, 8_000, 11_000, 30_000], 360)
        trades = [dict(entry="2", exit="3", pnl=-500, side=1, ounces=20),
                  dict(entry="5", exit="6", pnl=300, side=-1, ounces=20)]
        rows = choices(d, trades)
        self.assertFalse(any(r["kind"] == "flat" for r in rows))
        for row in rows[1:]:
            self.assertEqual(row["linked"], row["pos"] == 0)
            if row["new"]:
                if row["pos"] == 0:
                    self.assertLess(int(row["new"]["exit"]), 5)
                else:
                    self.assertGreater(int(row["new"]["entry"]), 3)
                self.assertEqual(row["net"], row["new"]["net"]+trades[1-row["pos"]]["pnl"])

    def test_prefix_not_banked_and_fewest_changes_matches_full_enumeration(self):
        days = [[option("base", [110000]), option("same", [780000, -710000]),
                 option("reverse", [490000])],
                [option("base", [190000]), option("same", [410000, -400000])],
                [option("base", [250000]), option("same", [380000, -250000])]]
        for allow in (FILTERS["all"], FILTERS["same"], FILTERS["reverse"]):
            paths = product(*[[r for r in rows if r["kind"] == "base" or allow(r)] for rows in days])
            best, low = 0, []
            for path in paths:
                bank = count = 0
                for row in path:
                    count += row["kind"] != "base"
                    best = max(best, bank+row["peak"])
                    if bank+row["peak"] >= 1000000:
                        low.append(count)
                    bank += row["net"]
            result = profile(days, allow)
            self.assertEqual((result["best"], result["changes"]), (best, min(low, default=None)))

    def test_uniform_daily_cap_and_minimum_days(self):
        self.assertEqual(threshold([100000]*15), 7143)
        self.assertIsNone(threshold([50000]*15))
        self.assertIsNone(threshold([1000000]*3+[None]*12))

    def test_allocation_matches_exhaustive_with_four_open_dates(self):
        curves = [[0, 400000, 760000, 910000], [0, 0, 0, 0], [0, 50000, 60000],
                  [0, 100000, 130000], [0, 120000, 150000], [0, 80000, 150000]]
        self.assertIsNone(allocation(curves[:4], 6))
        result = allocation(curves, 6)
        totals = [(sum(steps), sum(row[k] for k, row in zip(steps, curves, strict=True)))
                  for steps in product(*(range(len(row)) for row in curves))
                  if sum(steps) <= 6 and not steps[1] and sum(k > 0 for k in steps) >= 4]
        self.assertEqual(result["best"], max(v for _, v in totals))
        self.assertEqual(result["minimum"], min(n for n, v in totals if v >= 1000000))


class ContestTest(unittest.TestCase):
    def test_symmetric_net_hurdle_ties_and_first_positive(self):
        for sign in (1, -1):
            d = day_of([200000+sign*x for x in (0, 0, -200, 150, -200, -210, -230, 0)], 360)
            first = order(d, 1, sign)
            for j in range(2, d.cutoff+1):
                view = prefix(d, j)
                hit = contest(*moves(view, *first[:3]))
                self.assertEqual(confirm(view, *first[:3]), hit)
                self.assertEqual(hit, (1, 2, 4, 140, 90) if j >= 6 else None)
        self.assertIsNone(contest(np.array([-5, 5, -10]), np.array([5, -5, 10])))
        self.assertIsNone(contest(np.array([1, -2, 3]), np.array([-1, 2, -3])))

    def test_turn_waits_after_exit_no_dependent_retries_or_gap(self):
        d = day_of([200000+x for x in (0, 0, -200, 130, -230, -250, -300, -400, -450)], 360)
        first = order(d, 1, 1)
        old = (first, order(d, 7, 1))
        paths, _, primary, _, _ = Contest()(d, old, 0)
        self.assertEqual(len(paths["close"]), 1)
        self.assertEqual(paths["close"][0][4], 5)
        self.assertEqual(paths["turn"][1][:2], (6, -1))
        self.assertIs(primary["turn"][0], first)
        d.times[4:] += 5
        self.assertIs(Contest()(d, old, 0)[0]["turn"], old)


class RunnerTest(unittest.TestCase):
    def test_cost_line_and_blocked_regular(self):
        d = day_of([200000+x for x in (0, 0, 1200, 1350, 1200, 60, -100, -200)], 342)
        early = cut(order(d, 1, 1), 3)
        self.assertEqual(extend(d, early)[4], 6)
        d.times[4:] += 15
        first = order(d, 4, -1)
        paths, _, primary, _, _ = Runner()(d, (early, first), 0)
        self.assertEqual(len(paths["runner"]), 1)
        self.assertIs(primary["runner"][0], first)

    def test_cannot_use_the_scheduled_open_to_earn_the_buffer(self):
        d = day_of([200000, 200000, 200800, 203000, 204000], 342)
        early = cut(order(d, 1, 1), 3)
        self.assertIs(extend(d, early), early)
