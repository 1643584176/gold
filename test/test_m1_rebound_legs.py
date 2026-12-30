import unittest

import numpy as np

from strategies.m1_execution import order
from strategies.m1_market import Day, QuoteBlock, prefix
from strategies.m1_rebound_legs import last_break, observe
from strategies.m1_rebound_paths import ANCHOR, freeze, response, reveal
from strategies.m1_rebound_replay import alternatives, eligible, event


def sample(now=-5, side=1, gap=None, tail=(-140, -141, 110, 60, 40), peak=120, first=210):
    prices = [0, 100, first, first-110, -140, -40, peak, now, *tail]
    c = 200000+side*np.array(prices)
    t = np.arange(len(c))+420
    if gap is not None:
        t[gap:] += 2
    stamps = [f"2023-03-21T07:{v-420:02}:00+00:00" for v in t]
    op = np.r_[c[0], c[:-1]]
    q = QuoteBlock(stamps, op, np.maximum(op, c)+5, np.minimum(op, c)-5, c, np.full(len(c), 20))
    return Day("2023-03-21", q, t, len(c)-1, stamps[-1])


def signal(day):
    return next(r for r in observe(day, 100, [])["rows"] if r["kind"] == "larger_lower")


class ReboundLegsTest(unittest.TestCase):
    def test_prefix_and_mirror(self):
        for s in (1, -1):
            day = sample(side=s)
            r = signal(day)
            self.assertEqual(signal(prefix(day, 8)), r)
            self.assertFalse(any(eligible(v) for v in observe(prefix(day, 7), 100, [])["rows"]))
            self.assertEqual((r["side"], r["previous"], r["width"], r["lower"]), (s, 210, 260, 90))
            self.assertEqual((r["status"], r["room"], r["bar"]), ("lost", 135, 7))
            self.assertTrue(eligible(r))
            self.assertEqual(event(day, r)["direction"], -s)

    def test_touch_and_cross_are_distinct(self):
        self.assertEqual(signal(sample(10))["status"], "held")
        self.assertEqual(signal(sample(0))["status"], "lost")
        self.assertEqual(signal(sample(-100, peak=0, first=120))["status"], "failed")
        for now in (-140, -141):
            day = sample(now)
            r = signal(day)
            self.assertFalse(eligible(r))
            outcome = reveal(day, r)["edge"]
            self.assertEqual(outcome["result"], "already" if now < -140 else "low")

    def test_tied_levels_and_gap_reset(self):
        c = [1, 150, 0, 130, -140, 110]
        turns = [(i, i+1, (-1)**i) for i in range(6)]
        self.assertEqual(last_break(c, 1, turns), dict(bar=4, levels=[0, 1]))
        self.assertFalse(any(eligible(r) for r in observe(sample(gap=5), 100, [])["rows"]))
        for day in (sample(gap=8), sample()._replace(cutoff=8)):
            self.assertEqual(event(day, signal(day)), {})
            self.assertIn(reveal(day, signal(day))["edge"]["result"], ("gap", "cutoff"))

    def test_two_races_share_the_same_confirmation(self):
        for s in (1, -1):
            day = sample(-35, s, tail=(-140, -141, 75, 90))
            result = reveal(day, signal(day))
            self.assertEqual(result["edge"]["stamp"], day.q.stamps[9])
            self.assertEqual(result["equal"]["stamp"], day.q.stamps[8])
            day = sample(-55, s, tail=(-141, 45, 90))
            result = reveal(day, signal(day))
            self.assertEqual((result["edge"]["result"], result["equal"]["result"]), ("low", "high"))
            self.assertEqual(result["equal"]["stamp"], day.q.stamps[9])

    def test_pairing_skips_an_absent_comparison_group(self):
        a = dict(signal(sample()), stamp=ANCHOR)
        b = dict(a, date="2022-03-07", stamp="2022-03-07T17:30:00+00:00", back=a["back"]+1)
        self.assertEqual(freeze([a]), [])
        self.assertEqual(freeze([a, b])[0]["dist"], (1, 0))

    def test_fresh_break_restarts_at_observed_close(self):
        for s in (1, -1):
            for sign, label in ((1, "back"), (-1, "deeper")):
                first = -150+sign*20
                day = sample(side=s, tail=(-150, -149, first, first+99, first+100, 10))
                r = signal(day)
                out = response(day, r, reveal(day, r)["edge"])
                self.assertEqual((out["depth"], out["first"]["result"]), (10, label))
                self.assertEqual(out["follow"]["stamp"], day.q.stamps[12])
                self.assertEqual(out["follow"]["result"], "high")
        for day in (sample(gap=10), sample()._replace(cutoff=10)):
            r = signal(day)
            out = response(day, r, reveal(day, r)["edge"])
            self.assertEqual(out["first"]["result"], "gap" if day.cutoff > 10 else "cutoff")
            self.assertIsNone(out["follow"])

    def test_entry_and_exit_are_separate_decisions(self):
        day = sample(tail=(0, 10, 20, 30, 40))
        r = event(day, signal(day))
        self.assertEqual((r["k"], r["orders"][1][1]), (8, day.q.stamps[10]))
        audit = {}
        base = (order(day, 1, 1),)
        plans, tags, primary, _ = alternatives(day, base, [r], audit)
        self.assertFalse(tags["enter"])
        self.assertEqual(plans["exit"][0][4], 8)
        self.assertEqual(primary["exit"][0][4], day.cutoff)
        self.assertEqual(len(audit), 1)
        for k, added in ((8, False), (9, True)):
            plans, tags, _, _ = alternatives(day, (order(day, k, 1),), [r], {})
            self.assertEqual(bool(tags["enter"]), added)
            self.assertEqual(plans["enter"][0][1], -1 if added else 1)
            self.assertEqual(plans["exit"][0][0], k)

    def test_entry_minute_stop_is_kept(self):
        day = sample()
        day.q.high[8] += 1500
        r = event(day, signal(day))
        self.assertFalse(r["early_exit"])
        self.assertEqual(r["orders"][1][1], day.q.stamps[8])
        plans = alternatives(day, (order(day, 9, 1),), [r], {})[0]
        self.assertEqual([tr[0] for tr in plans["enter"]], [8, 9])
