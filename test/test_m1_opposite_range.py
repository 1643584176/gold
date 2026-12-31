import unittest
from itertools import permutations

import numpy as np

from strategies.m1_market import Day, QuoteBlock, prefix
from strategies.m1_opposite_range import (common_support, contrast, forecast, frequencies,
                                          inspect, matched, nearest, ranges, triples, truncated)
from strategies.m1_range_separation import events, observations


def example(mirror=False):
    low = np.array([300, 215, 155, 95, 140, 210, 250, 260])
    high = np.array([320, 260, 175, 115, 180, 240, 280, 290])
    close = np.array([310, 240, 165, 100, 155, 230, 270, 275])
    if mirror:
        low, high, close = 500-high, 500-low, 500-close
    q = QuoteBlock([str(i) for i in range(8)], close.copy(), high, low, close, np.full(8, 20))
    return Day("2025-01-07", q, np.arange(8), 7, "7")


def sample(k, state, dist, result=1, side=1):
    return dict(k=k, side=side, distance=dist, result=result, zone=None if state == "absent" else (1, 2, 3),
                state="clear" if state in ("far", "absent") else state)


class OppositeRangeTest(unittest.TestCase):
    def test_latest_is_filled_older_zone_survives_and_mirror_agrees(self):
        for reverse in (False, True):
            day = example(reverse)
            seq = list(events(day))
            self.assertEqual([e[2] for e in seq], [3, 4, 6])
            expected = ("inside", (3, 200, 325) if reverse else (3, 175, 300))
            self.assertEqual(list(ranges(day, seq))[-1], expected)
            self.assertEqual(truncated(prefix(day, 6), seq[:2], seq[-1]), expected)
            self.assertIsNotNone(inspect(day, observations(day, seq)[0]))

    def test_near_edge_inside_far_edge_filled_and_equal_distance_reachable(self):
        day = example()
        signals = [(0, 1, 3, -1, 145), (3, 4, 6, 1, 50)]
        for price, state, active in [(124, "clear", True), (125, "ahead", True),
                                     (175, "inside", True), (300, "clear", False)]:
            day.q.close[5] = price
            self.assertEqual(list(ranges(day, signals))[-1],
                             (state, (3, 175, 300) if active else None))

    def test_wick_does_not_fill_but_intervening_close_and_missing_bar_do(self):
        day = example()
        seq = list(events(day))
        day.q.high[4] = 330
        self.assertEqual(list(ranges(day, seq))[-1][0], "inside")
        day.q.close[4] = 300
        self.assertEqual(list(ranges(day, seq))[-1], ("clear", None))
        day = example()
        day.times[4:] += 1
        # The original three anchors straddle the gap, so even the new event is invalid.
        self.assertIsNone(truncated(prefix(day, 6), seq[:2], seq[-1]))
        # Insert an inside bar before the gap so all three new anchors are on its far side.
        q = QuoteBlock([str(i) for i in range(9)], *(np.insert(v, 3, v[2]) for v in day.q[1:]))
        day = Day(day.date, q, np.array([0, 1, 2, 3, 6, 7, 8, 9, 10]), 8, "8")
        seq = list(events(day))
        self.assertEqual([e[2] for e in seq], [3, 7])
        self.assertEqual(list(ranges(day, seq))[-1], ("clear", None))
        self.assertEqual(truncated(prefix(day, 7), seq[:1], seq[-1]), ("clear", None))

    def test_pending_open_and_later_prices_cannot_change_label(self):
        day = example()
        seq = list(events(day))
        expected = list(ranges(day, seq))
        day.q.op[6] = 1
        day.q.close[6:] = 500
        self.assertEqual(list(ranges(day, list(events(day)))), expected)
        self.assertEqual(truncated(prefix(day, 6), seq[:2], seq[-1]), expected[-1])

    def test_any_modified_legacy_passage_invalidates_the_comparison(self):
        day = example()
        rows = observations(day, list(events(day)))[0]
        rows[-1][6] += 1
        self.assertIsNone(inspect(day, rows))

    def test_unique_pairs_minimize_total_distance_without_outcome_selection(self):
        a = [sample(i, "inside", x) for i, x in enumerate([180, 154, 121])]
        b = [sample(i+10, "absent", x) for i, x in enumerate([113, 159, 125, 102, 199])]
        left = nearest(a, b)
        self.assertEqual(len(left), 3)
        self.assertEqual(len({y["k"] for x, y in left}), 3)
        def cost(seq):
            return sum(abs(x["distance"]-y["distance"]) for x, y in seq)
        self.assertEqual(cost(left), min(cost(zip(a, p)) for p in permutations(b, len(a))))
        self.assertEqual(left, [(y, x) for x, y in nearest(b, a)])
        changed = [dict(r, result=-1) for r in b]
        self.assertEqual([y["k"] for x, y in left], [y["k"] for x, y in nearest(a, changed)])

    def test_same_direction_and_distance_bucket_unresolved_stay_in_match(self):
        group = [sample(1, "inside", 199), sample(2, "absent", 200),
                 sample(3, "far", 199, side=-1), sample(4, "absent", 133, result=0)]
        self.assertEqual(matched(group, "inside", "clear", 100), [(group[0], group[3])])
        self.assertEqual(frequencies(group)["clear"]["unresolved"], 1)
        out = contrast({"2026-01-01": group}, "inside", "clear", 100)
        self.assertEqual(out["counts"]["unknown"], 1)
        self.assertNotIn("delta_pp", out)
        self.assertEqual(list(triples(group, "inside")), [])

    def test_three_way_comparison_uses_identical_focal_observations(self):
        group = [sample(1, "inside", 210), sample(2, "inside", 230),
                 sample(3, "far", 225, -1), sample(4, "absent", 224)]
        t = common_support({"2025-01-01": group}, "inside")
        self.assertEqual(t["ids"]["2025-01-01"], [[2, 3, 4]])
        self.assertEqual(t["counts"]["inside"], 1)
        self.assertEqual(t["counts"]["far"], 0)

    def test_forecast_never_updates_on_evaluation_outcomes(self):
        train = [sample(i, "inside", 180, -1) for i in range(20)]
        train += [sample(i+20, "absent", 185, 1) for i in range(25)]
        rows = {"2025-01-01": train, "2026-01-01": [sample(80, "inside", 180, -1)],
                "2026-02-01": [sample(81, "inside", 180, 1), sample(82, "inside", 180, 0)]}
        old = forecast(rows)
        self.assertEqual(old["total"]["group_fixed"], 1)
        self.assertEqual(old["total"]["group_spoiled"], 1)
        self.assertEqual(old["total"]["unresolved"], 1)
        rows["2026-01-01"] *= 100
        self.assertEqual(old["months"]["2026-02"], forecast(rows)["months"]["2026-02"])
