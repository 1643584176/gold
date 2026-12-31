import unittest

import numpy as np

from strategies.m1_market import Day, QuoteBlock, prefix
from strategies.m1_quote_loss_pairs import distance, eligible, match, snapshot
from strategies.m1_quote_loss_review import compare, follow, reveal


def session():
    n = 180
    date = "2025-02-10"
    t = [f"{date}T{i//60:02d}:{i%60:02d}:00+00:00" for i in range(n)]
    p = np.full(n, 300000)
    q = QuoteBlock(t, p.copy(), p+20, p-20, p.copy(), np.full(n, 20))
    return Day(date, q, np.arange(n), n-1, t[-1])


def row(d, loss=100, kind="never"):
    return dict(day=d, start=d, vol=100, side=1, clock=360, now=-loss, group=kind)


class QuoteLossTest(unittest.TestCase):
    def test_matching_limits_are_inclusive(self):
        a = row("2025-01-01")
        b = dict(row("2025-01-02", 120, "gave_back"), vol=125, clock=480)
        self.assertEqual(distance(a, b), 6)
        for v in (dict(day=a["day"]), dict(day="2026-01-02"), dict(now=0), dict(now=-121),
                  dict(vol=126), dict(side=-1), dict(clock=481), dict(group="never")):
            self.assertIsNone(distance(a, dict(b, **v)))

    def test_maximum_size_beats_first_available(self):
        a, b = row("2025-01-01"), row("2025-01-02", 119)
        c, d = row("2025-01-03", 101, "gave_back"), row("2025-01-04", 81, "gave_back")
        pairs, candidates = match([a, b, c, d])
        self.assertEqual(len(candidates), 4)
        self.assertEqual({(x["never"], x["gave_back"]) for x in pairs},
                         {(a["start"], d["start"]), (b["start"], c["start"])})

    def test_coverage_uses_only_clocks_after_break(self):
        d = session()
        a = dict(day=d.date, j=75, path=[300000]*16, stamp=d.q.stamps[75])
        d.q.close[76] += 1
        self.assertEqual(list(eligible([dict(b=a)], {d.date:d})), [(a, 77, 1)])
        d.times[130:] += 1
        self.assertEqual(list(eligible([dict(b=a)], {d.date:d})), [])

    def test_starting_loss_is_frozen_at_open(self):
        d = session()
        d.q.op[78] += 70
        a = snapshot(prefix(d, 93), dict(j=75), 77, 1)
        self.assertEqual((a["now"], a["best"], a["group"]), (-60, 10, "gave_back"))
        d.q.close[92:] += 5000
        d.q.op[93:] -= 1000
        self.assertEqual(snapshot(d, dict(j=75), 77, 1), a)
        path = reveal(d, a)
        self.assertEqual((path["net"][0], path["close"][0]), (-1060, 4940))
        d.q.op[92] += 1
        self.assertIsNone(reveal(d, a))

    def test_cost_and_spread_for_short_mark(self):
        d = session()
        d.q.spread[91:93] = [45, 31]
        a = snapshot(d, dict(j=75), 77, -1)
        self.assertEqual((a["now"], a["group"]), (-85, "never"))
        d.q.op[93] -= 80
        path = reveal(d, a)
        self.assertEqual((path["net"][0], path["close"][0]), (9, -71))
        self.assertEqual(path["extreme"][0], -105)
        r = follow(path, a["now"])
        self.assertTrue(r["recovered"])
        self.assertEqual(r["intrabar"], 20)
        self.assertFalse(r["confirmed"])

    def test_first_net_positive_and_censored_adverse_move(self):
        p = dict(net=[-200, 0, 10, -900], close=[-190, 0, 15, -910],
                 extreme=[-215, -225, -15, -935])
        a = follow(p, -100)
        self.assertEqual((a["first"], a["adverse"], a["change"]), (3, 100, -800))
        self.assertFalse(a["recovers_first"])
        self.assertEqual(a["intrabar"], 125)
        b = follow(p, -100, -10)
        self.assertIsNone(b["first"])
        self.assertEqual((b["adverse"], b["change"]), (800, -800))

    def test_normalization_keeps_increments_and_changes_recovery(self):
        rows = dict(a=dict(now=-10), b=dict(now=-20))
        pairs = [dict(never="a", gave_back="b")]
        paths = dict(a=dict(net=[5], close=[5], extreme=[-10]),
                     b=dict(net=[-5], close=[-5], extreme=[-20]))
        raw, adjusted = (compare(pairs, rows, paths, align=t) for t in (False, True))
        self.assertEqual(raw["recoveries"], {"10": 1})
        self.assertEqual(adjusted["recoveries"], {"00": 1})
        self.assertEqual(raw["change"], adjusted["change"])
