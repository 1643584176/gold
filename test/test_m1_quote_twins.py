import unittest
from collections import Counter, defaultdict

import numpy as np

from strategies.m1_market import Day, QuoteBlock, prefix
from strategies.m1_quote_conflicts import events, status
from strategies.m1_quote_separation import (
    attribution, before, excursion, first_break, horizon_check, separation,
)
from strategies.m1_quote_twins import match, origins, select
from strategies.m1_quote_unseal import measure


def sample(date="2025-01-02", n=100):
    stamps = [f"{date}T{j//60:02d}:{j%60:02d}:00+00:00" for j in range(n)]
    p = np.full(n, 300000)
    block = QuoteBlock(stamps, p.copy(), p+20, p-20, p.copy(), np.full(n, 20))
    block.close[10] -= 100
    return Day(date, block, np.arange(n), n-1, stamps[-1])


class QuoteTest(unittest.TestCase):
    def test_exact_ask_year_and_different_date(self):
        pool, counts = defaultdict(list), Counter()

        def add(date, spread=20):
            d = sample(date)
            d.q.spread[15] = spread
            return match(prefix(d, 16), [None]*16, pool, counts)

        self.assertEqual(add("2025-01-02"), [])
        self.assertEqual(add("2025-01-03", 21), [])
        self.assertEqual(add("2025-01-04")[0][0], 0)
        self.assertEqual(add("2026-01-05"), [])

    def test_future_independent_and_contiguous(self):
        day = sample()
        self.assertIn((15, 1), origins(day))
        day.q.close[16:] += 500
        self.assertEqual(origins(prefix(day, 16)), [(15, 1)])
        self.assertIn((15, 1), origins(day))
        day.times[8:] += 1
        self.assertNotIn((15, 1), origins(day))

    def test_closest_then_no_shared_bar(self):
        def row(day, j):
            return dict(day=day, j=j, stamp=f"{day}-{j}")
        a, b = row("a", 20), row("b", 20)
        v = select([(40, row("c", 20), b), (10, a, b),
                    (5, row("a", 51), row("b", 52)), (20, row("a", 52), row("d", 52))])
        self.assertEqual([p["distance2"] for p in v], [10, 20])

    def test_directional_costs_and_missing_quotes(self):
        d = sample()
        d.q.op[31] += 133
        d.q.spread[[15, 30, 31]] = [23, 46, 99]
        for side, expected in [(1, 70), (-1, -219)]:
            r = dict(j=15, side=side)
            self.assertEqual(measure(d, r)["same"], expected)
        self.assertEqual(measure(d._replace(cutoff=30), r)["reason"], "cutoff")
        self.assertEqual(measure(d._replace(cutoff=31), r)["reason"], "ok")
        d.times[21:] += 1
        self.assertEqual(measure(d, r)["reason"], "gap")

    def test_past_hour_excludes_matched_prices(self):
        d = sample()
        d.q.high[60:] += 200
        self.assertEqual(before(d, dict(j=75)), 40)
        self.assertIsNone(before(d, dict(j=74)))

    def test_conflict_precedes_new_fill_and_only_counts_once(self):
        d = sample()
        st = d.q.stamps
        d.q.close[2] += 120
        def fill(i, j, side):
            return dict(entry=st[i], exit=st[j], side=side, price=300030)
        rows = [fill(1, 7, 1)]*2+[fill(4, 8, -1), fill(5, 9, -1)]
        records, counts = events(d, rows)
        self.assertEqual(counts["opposite"], 1)
        self.assertEqual(len(records), 1)
        self.assertEqual(records[0]["stamp"], st[3])
        self.assertTrue(records[0]["fresh_loss"])
        self.assertEqual(records[0]["group"], "lost")
        self.assertEqual(status(d, 1, 2, 1, 300030)["group"], "held")
        self.assertEqual(status(d, 1, 2, -1, 300050)["group"], "never")
        v, n = events(d, rows[:3]+[fill(4, 9, 1)])
        self.assertEqual((len(v), n["ambiguous"]), (0, 1))

    def test_separation_waits_for_strict_close_and_uses_next_open(self):
        a, b = sample(), sample("2025-01-03")
        def row(d):
            return dict(day=d.date, stamp=d.q.stamps[15], j=15, side=1,
                        path=d.q.close[:16].tolist())
        pair = dict(a=row(a), b=row(b))
        days = {a.date:a, b.date:b}
        self.assertEqual(separation(pair, days)["kind"], "inside")
        a.q.close[17] += 90
        a.q.op[18] += 100
        a.q.close[18] += 200
        a.q.op[19] += 150
        a.q.op[20] += 300
        self.assertEqual(first_break(a, row(a)), (2, 1))
        result = separation(pair, days)
        path = result["lead"]["path"]
        self.assertEqual((path["best"], path["finish"], path["next_net"]), (140, -160, -10))
        self.assertEqual(attribution([path])["gave_back"]["kept_next"], 0)
        b.q.close[17] -= 200
        self.assertEqual(separation(pair, days)["kind"], "tie")
        a.q.close[17:19] = b.q.close[17] = 300000
        b.q.close[30] -= 200
        self.assertEqual(separation(pair, days)["kind"], "late")

    def test_short_marks_use_exit_ask(self):
        d = sample()
        d.q.op[31] -= 100
        d.q.close[30] -= 90
        d.q.spread[30] = 37
        p = excursion(d, dict(j=15), 14, -1)
        self.assertEqual((p["first"], p["finish"], p["next_net"]), ("along", 23, 23))
        self.assertEqual(p["finish"], measure(d, dict(j=29, side=-1), 1)["same"])

    def test_same_entries_in_longer_windows(self):
        d = sample(n=180)
        d.q.op[55] += 150
        entries = [(dict(day=d.date, j=j, stamp=d.q.stamps[j]), 2, 1) for j in (15, 47, 110)]
        v = horizon_check(entries, {d.date:d})
        self.assertEqual(v["excluded"], {"overlap": 1})
        self.assertEqual(v["to_60"]["15"]["never_positive"], {"gave_back": 1, "never_positive": 1})
        for key in ("original", "15", "30", "60"):
            self.assertEqual(sum(g["n"] for g in v["horizons"][key].values()), 2)
        d.times[65:] += 1
        self.assertEqual(horizon_check(entries, {d.date:d})["excluded"]["gap"], 1)
