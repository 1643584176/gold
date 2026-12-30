import unittest

import numpy as np

from strategies.m1_swing_boxes import bounds, contexts, evaluate


class SwingBoxTest(unittest.TestCase):
    def test_two_nearby_highs_and_lows_with_separate_zones(self):
        self.assertEqual(bounds([100, 125, 110, 130], 10), (100, 130))
        self.assertEqual(bounds([125, 100, 130, 110], 10), (100, 130))
        self.assertIsNone(bounds([100, 120, 111, 125], 10))
        self.assertIsNone(bounds([100, 110, 110, 120], 10))

    def test_confirmed_box_is_frozen_and_prefix_reproducible(self):
        price = np.array([100, 120, 100, 120, 110, 120, 110, 145, 135, 145, 135, 145, 135, 146])
        t = np.arange(len(price))
        observations = list(contexts(price, t, 10))
        for i, side, state in observations:
            self.assertEqual(list(contexts(price[:i+1], t[:i+1], 10))[-1], (i, side, state))
            if i <= 4:
                self.assertEqual(state["kind"], "none")
            elif i <= 11:
                self.assertEqual((state["low"], state["high"], state["formed"]), (100, 120, 4))
            else:
                self.assertEqual((state["low"], state["high"], state["shift"]), (135, 145, side))
        self.assertEqual([s["kind"] for _, _, s in observations[4:8]],
                         ["inside", "inside", "outward", "inward"])

    def test_unobserved_between_confirmations_and_gap_reset(self):
        price = np.array([100, 120, 100, 120, 110, 120, 128, 118])
        t = np.arange(len(price))
        self.assertEqual(list(contexts(price, t, 10))[-1][2]["kind"], "returned")
        t[6:] += 1
        self.assertEqual(list(contexts(price, t, 10))[-1][2]["kind"], "none")

    def test_keep_all_rows_without_boxes_and_skip_unknown_labels(self):
        events = [dict(date=f"{year}-01-{i:02d}", bar=f"{year}-01-{i:02d}T08:00",
                       box=dict(kind="none", shift=0, location=0., width=0.),
                       side=1, alignment=[1, -1], pattern=None, large=i == 1)
                  for year in (2019, 2020) for i in range(1, 5)]
        events[-1]["large"] = None
        rows = evaluate(events, {})
        self.assertEqual(len(rows), 4)
        for r in rows:
            self.assertEqual(r["p"]["h1"], r["p"]["h1_box"])
            self.assertEqual(r["p"]["blend"], r["p"]["blend_box"])
