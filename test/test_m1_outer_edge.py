import unittest
from collections import Counter, defaultdict

import numpy as np

from strategies.m1_bollinger_review import verify
from strategies.m1_execution import net, order
from strategies.m1_market import Day, QuoteBlock, prefix
from strategies.m1_outer_edge import branch, equal, frozen, observe
from strategies.m1_outer_replay import plans
from strategies.m1_outer_review import collect


# Relative cents, including the twenty closes before a fresh crossing.
DRIVE = [170, 159, 158, 192, 179, 176, 165, 98, 135, 138, 136, 141, 147, 128, 119,
         137, 128, 137, 178, 130, 69, 58, 39, 32, 36, 30, -3, 14, -21, -67, -72]
BOUNCE = [-45, -55, -66, -70, -79, -69, -73, -80, -59, -57, -30, -38, -69, -50,
          -71, -60, -103, -61, -57, -41, 0, -21, -32, -52, -1, 18, 8, 67, 92]


def sample(values, sign=1, gap=None):
    c = 200000+sign*np.array([*values, 0], dtype=np.int64)
    op = np.r_[c[0], c[:-1]]
    times = np.arange(len(c))+420
    if gap is not None:
        times[gap:] += 2
    stamps = [f"2022-11-14T07:{v-420:02}:00+00:00" for v in times]
    q = QuoteBlock(stamps, op, np.maximum(op, c)+3, np.minimum(op, c)-3, c, np.full(len(c), 20))
    return Day("2022-11-14", q, times, len(c)-1, stamps[-1])


class OuterEdgeTest(unittest.TestCase):
    def test_mirror_and_prefix(self):
        for sign in (1, -1):
            day = sample(DRIVE, sign)
            rows = observe(day)
            r = rows[0]
            self.assertEqual((r["side"], r["back"]["state"], r["back"]["move"]), (sign, "worse", -33))
            self.assertEqual((r["back"]["bounce"], r["second"]["vs_far"]), (4, -35))
            self.assertEqual((branch(r), rows[1]["rank"]), ("drive", 2))
            self.assertIsNone(branch(observe(prefix(day, 26))[0]))
            self.assertEqual(observe(prefix(day, 27))[0]["second"], r["second"])
            self.assertTrue(collect(defaultdict(Counter), r, equal(day, r, 50)))

    def test_frozen_touch_and_both_sides(self):
        self.assertEqual(frozen(90, 1, 2000, 10000), 0)
        self.assertEqual(frozen(110, -1, 2000, 10000), 0)
        self.assertEqual(frozen(91, 1, 2000, 10000), 1)
        self.assertEqual(frozen(111, -1, 2000, 10000), -1)

    def test_bounce_has_to_keep_the_first_close(self):
        for sign in (1, -1):
            r = observe(sample(BOUNCE, sign))[0]
            self.assertEqual((r["back"]["state"], branch(r)), ("restored", "bounce"))
            self.assertEqual(r["second"]["vs_first"], 1)
            self.assertIsNone(branch(observe(sample(BOUNCE[:24]+[0, 18], sign))[0]))

    def test_no_return_or_gap_or_jump(self):
        for gap, state in ((22, "unreturned"), (26, "waiting")):
            day = sample(DRIVE, gap=gap)
            r = observe(day)[0]
            self.assertEqual((r["route"], r["limit"]), (state, "gap"))
            self.assertEqual(equal(day, r, 500)["first"][0], "gap")
        self.assertEqual(observe(sample(DRIVE[:21]+[500]))[0]["route"], "jump")
        self.assertEqual(observe(sample(DRIVE[:21]+[160]))[0]["route"], "middle")

    def test_drive_needs_no_late_recovery(self):
        row = observe(sample(DRIVE))[0]
        row["second"]["ever"] = True
        self.assertIsNone(branch(row))

    def test_after_the_second_close_original_priority_and_fixed_stop(self):
        for sign in (1, -1):
            day = sample(DRIVE, sign)
            base = (order(day, 27, sign),)
            self.assertEqual(plans(day, base, 500)[1]["drive"], {})
            day = sample(DRIVE, sign, gap=27)
            self.assertEqual(plans(day, base, 500)[4]["no_open"], 1)

    def test_outward_trade_exits_on_mean_from_the_breached_side(self):
        for sign in (1, -1):
            day = sample(DRIVE[:27]+[10, 160, 140, 130], sign)
            base = (order(day, 29, sign),)
            paths, _, regular, details, _ = plans(day, base, 500)
            self.assertEqual(regular["drive"], base)
            tr = paths["drive"][0]
            i, side, entry, stop, j, mark = tr[:6]
            self.assertEqual((i, side, j), (27, -sign, 29))
            self.assertEqual(side*(entry-stop), 500)
            meta = details[day.q.stamps[i]]
            t = dict(meta, price=entry, stop=stop, side=side, fill=mark-side*10, event=meta["reason"],
                     ounces=20, pnl=net(tr))
            self.assertEqual(verify(day, t, i, j, 500, band_side=sign), 1200)

    def test_first_close_cannot_fill_if_next_open_is_liquidation(self):
        day = sample(DRIVE[:27])
        base = (order(day, 1, 1),)
        paths, _, _, _, stats = plans(day, base, 500)
        self.assertEqual(stats["no_open"], 1)
        self.assertEqual(paths["both"], base)
