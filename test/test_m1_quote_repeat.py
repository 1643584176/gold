import unittest
from collections import Counter

import numpy as np

from strategies.m1_market import Day, QuoteBlock, prefix
from strategies.m1_quote_repeat import anchors, comparison_cost, event, extract, match, separate, waves
from strategies.m1_quote_repeat_early import stages
from strategies.m1_quote_repeat_review import observe, side_stats


def session(prices, date="2025-01-13"):
    n = 90
    stamps = [f"{date}T{i//60:02d}:{i%60:02d}:00+00:00" for i in range(n)]
    p = np.full(n, 320000)
    p[:len(prices)] += prices
    q = QuoteBlock(stamps, p.copy(), p+50, p-50, p.copy(), np.full(n, 20))
    return Day(date, q, np.arange(n), n-1, stamps[-1])


def make(values, sign=1):
    d = session([0, sign*500, 0]+[sign*v for v in values])
    return d, event(d, 0, sign, 3+len(values), Counter())


class RepeatTest(unittest.TestCase):
    def test_skip_trivial_returns_and_stop_at_second(self):
        values = np.array([0, 399, 0, 400, 450, -2, 0, 410, 0, 900, 0])
        self.assertEqual(waves(values, 400), ([(3, 4, 5), (7, 7, 8)], None))
        self.assertEqual(waves(values[:8], 400), ([(3, 4, 5)], 410))

    def test_price_anchors_fixed_at_first_observation(self):
        d = session([0, 399, 400, 401, -1, 401, 0])
        self.assertEqual(list(anchors(d, 0, 6)), [0, 2, 4, 5])
        self.assertEqual(list(anchors(prefix(d, 3), 0, 3)), [0, 2])

    def test_tie_and_one_close_outside_are_different(self):
        for sign in (-1, 1):
            for peak, kind in ((480, "short"), (500, "equal"), (501, "single")):
                d, r = make([peak, 0], sign)
                self.assertEqual((r["kind"], r["side"]), (kind, -sign))
                self.assertEqual(r, event(prefix(d, 5), 0, sign, 5, Counter()))

    def test_first_reclaim_is_known_before_a_later_rebreak(self):
        d, r = make([530, 490, 510, 0])
        self.assertEqual((r["outside"], r["kind"], r["inside"]), (2, "multiple", 4))
        signals = list(stages(prefix(d, 5), 0, 1, 5))
        self.assertEqual([(v["stage"], v["j"]) for v in signals], [("break", 3), ("inside", 4)])
        self.assertEqual(signals, list(stages(d, 0, 1, 7)))
        self.assertEqual(signals[-1]["bars"], 1)

    def test_a_break_does_not_require_a_future_return(self):
        d, r = make([530, 620, 820])
        self.assertIsNone(r)
        counts = Counter()
        event(d, 0, 1, 6, counts)
        self.assertEqual(counts["broken_open"], 1)
        self.assertEqual([v["stage"] for v in stages(d, 0, 1, 6)], ["break"])

    def test_third_excursion_cannot_replace_second(self):
        d, r = make([460, 0, 700, 0])
        self.assertEqual(r["kind"], "short")
        self.assertEqual(list(stages(d, 0, 1, 7)), [])

    def test_reset_after_gap_and_reject_missing_next_open(self):
        d, r = make([460, 0])
        self.assertTrue(extract(d, Counter()))
        d.times[3:] += 1
        self.assertEqual(extract(d, Counter()), [])
        d, r = make([510, 0])
        d.times[5:] += 1
        counts = Counter()
        self.assertIsNone(event(d, 0, 1, 5, counts))
        self.assertEqual(counts["no_next"], 1)

    def test_nonoverlap_cannot_use_current_close_for_previous_resolution(self):
        d = session([0, 0, 0, 0, 0, 800, 0])
        rows = [dict(j=j, anchor=0, unit=400) for j in [2, 3, 5, 6]]
        self.assertEqual([r["j"] for r in separate(d, rows)], [2, 6])

    def test_matching_side_volatility_age_and_no_reuse(self):
        a = dict(day="2025-01-02", stamp="a", kind="single", side=1, minute=90, depth=500,
                 vol=80, unit=400, old=480)
        b = dict(a, day="2025-01-03", stamp="b", kind="short", minute=210, depth=625,
                 vol=100, old=800)
        self.assertEqual(comparison_cost(a, b), 3)
        self.assertIsNone(comparison_cost(a, b, strict=True))
        for delta in (dict(side=-1), dict(day=a["day"]), dict(day="2026-01-06"),
                      dict(minute=211), dict(vol=101), dict(depth=626), dict(vol=None)):
            self.assertIsNone(comparison_cost(a, dict(b, **delta)))
        c = dict(b, stamp="c", day="2025-01-09", minute=60)
        self.assertEqual([v["short"] for v in match([a, b, c], ("single",))], ["c"])

    def test_center_costs_and_unresolved_marks(self):
        d, row = make([530, 0])
        d.q.op[5] += 55
        d.q.close[5] -= 370
        d.q.op[6] -= 360
        d.q.spread[5] = 30
        hit = observe(d, row, 400)
        self.assertEqual((hit["outcome"], hit["along2"], hit["cost2"]), ("continue", 820, 130))
        d.times[7:] += 1
        other = observe(d, row, 800)
        self.assertEqual((other["outcome"], other["marked2"]), ("gap", 820))
        self.assertEqual(side_stats([hit, other])["marked"], 410)
