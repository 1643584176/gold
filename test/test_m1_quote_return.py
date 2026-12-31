import unittest

import numpy as np

from strategies.m1_market import Day, QuoteBlock, prefix
from strategies.m1_quote_arrivals import arrivals, comparable, select
from strategies.m1_quote_arrival_review import joint, race
from strategies.m1_quote_return import distance, match, trace
from strategies.m1_quote_return_review import passage


def session(date="2025-04-01", n=90):
    stamps = [f"{date}T{j//60:02d}:{j%60:02d}:00+00:00" for j in range(n)]
    p = np.full(n, 300000)
    q = QuoteBlock(stamps, p.copy(), p+10, p-10, p.copy(), np.full(n, 20))
    return Day(date, q, np.arange(n), n-1, stamps[-1])


def loss_path(values, now=-100):
    day = session()
    row = dict(day=day.date, start=day.q.stamps[0], k=0, vol=120, side=1,
               price=300000, now=now)
    day.q.close[15:] -= 60
    day.q.op[15:] -= 60
    for i, value in enumerate(values, 15):
        day.q.close[i] = day.q.op[i+1] = 300040+value
    return day, row


def event(values, **kwargs):
    return trace(*loss_path(values), **kwargs)


class ReturnTest(unittest.TestCase):
    def test_outer_first_and_nonreturn_categories(self):
        for values, status in (([-20, 0, -110], "before_covered"),
                               ([-210], "direct_double"), ([1], "direct_covered"),
                               ([-150, -200], "before_double"), ([-150, 1], "overshoot_covered"),
                               ([-45, -220], "overshoot_double"), ([-68, -122], "no_half"),
                               ([-45, -60], "no_return"), ([-45, -110], "late")):
            self.assertEqual(event(values, minutes=len(values))["status"], status)

    def test_first_close_must_reach_half_including_odd_cents(self):
        d, r = loss_path([-51, -151, -152, -101, -220], -101)
        u = trace(d, r)
        self.assertEqual((u["first"], u["elapsed"], u["group"]), (3, 4, "reclaimed"))
        self.assertEqual(trace(prefix(d, 20), r), u)
        d.q.op[19] = 300045
        self.assertEqual(trace(d, r)["status"], "gap_covered")

    def test_short_next_ask_uses_previous_spread(self):
        d, r = loss_path([])
        r["side"] = -1
        d.q.close[15:17] = [299990, 300030]
        d.q.spread[15:18] = [20, 35, 100]
        d.q.op[17] = 300050
        u = trace(d, r)
        self.assertEqual((u["group"], u["touch"], u["mark"]), ("faded", -105, -125))

    def test_calipers_and_no_replacement(self):
        x = event([-150, -100])
        y = dict(event([-50, -105]), day="2025-05-01", start="y", elapsed=7, vol=150, mark=-120)
        self.assertEqual(distance(x, y), 6)
        self.assertIsNone(distance(x, dict(y, elapsed=8)))
        self.assertIsNone(distance(x, dict(y, vol=151)))
        self.assertIsNone(distance(x, dict(y, mark=-121)))
        pairs, candidates = match([x, y, dict(y, start="z", mark=-100)])
        self.assertEqual((len(pairs), len(candidates), pairs[0]["faded"]), (1, 3, "z"))

    def test_recenter_uses_next_open_and_keeps_intrabar_conflict(self):
        d, r = loss_path([-40, -125, -205, 10])
        e = trace(d, r)
        d.q.high[17] = 300080
        d.q.low[17] = 299700
        a = passage(d, e, 5, e["now"])
        b = passage(d, e, 5, e["mark"])
        self.assertEqual((a["result"], b["result"], a["intrabar"]), ("double", "covered", "both"))
        self.assertEqual(passage(d, e, 1, e["mark"])["result"], "unresolved")
        self.assertIsNone(passage(d, e, 44, e["now"]))

    def test_gap_in_observation(self):
        d, r = loss_path([-40, -125, -205])
        d.times[17:] += 1
        self.assertEqual(trace(d, r)["status"], "incomplete")


def approach(date, side=1, spread=20):
    day = session(date)
    day.q.close[1:3] -= np.array([500, 200])*side
    day.q.spread[3] = spread
    return day


class ArrivalTest(unittest.TestCase):
    def test_price_must_have_been_visited_before_excursion(self):
        d = approach("2025-04-01")
        a = list(arrivals(prefix(d, 4)))
        self.assertEqual((len(a), a[0]["depth"], a[0]["side"]), (1, 500, 1))
        d.q.close[0] -= 1
        self.assertEqual(list(arrivals(d)), [])
        d.q.close[0] += 1
        d.times[2:] += 1
        self.assertEqual(list(arrivals(d)), [])

    def test_exact_ask_opposite_sign_and_unique_day(self):
        a = approach("2025-04-01")
        b = approach("2025-04-02", -1, 21)
        c = approach("2025-04-03", -1)
        d = approach("2025-04-04", -1)
        counts, pairs = select({r.date:r for r in (d, c, b, a)})
        self.assertEqual(counts["pairs"], 1)
        self.assertEqual(pairs[0]["later"]["day"], c.date)
        x, y = pairs[0]["earlier"], pairs[0]["later"]
        self.assertTrue(comparable(x, dict(y, minute=123, depth=625)))
        self.assertFalse(comparable(x, dict(y, minute=124)))

    def test_measurement_restarts_from_next_open(self):
        d = approach("2025-04-01")
        row = next(arrivals(d))
        d.q.op[4] += 100
        d.q.close[4:7] += np.array([400, 450, -280])
        d.q.op[7] -= 50
        r = race(d, row)
        self.assertEqual((r["waited"], r["outcome"], r["remains"]), (3, "reverse", False))
        self.assertEqual(race(d, row, 2)["outcome"], "cutoff")
        d.times[7:] += 1
        self.assertEqual(race(d, row)["outcome"], "gap")
        self.assertEqual(joint(r, race(d, row)), "incomplete")
