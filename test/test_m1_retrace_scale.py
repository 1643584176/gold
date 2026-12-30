import unittest

import numpy as np

from strategies.m1_range_memory import profile
from strategies.m1_retrace_scale import MODELS, adjusted, compare, forecast, overlap, scales


def row(year, band, end, side=1):
    return dict(bar=f"{year}-02-01", launch=f"{year}-01-31", band=band, end=end, side=side,
                unit=100, extension=420, trend=1, prior=1, box=0, edge=None, old=900,
                h1=1, h4=-1, scores={k: .5 for k in MODELS})


class ScaleTest(unittest.TestCase):
    def test_excluding_yesterday_preserves_group_and_uses_twenty_ranges(self):
        history = [dict(width=800, gap=False) for _ in range(21)]
        history[0]["width"] = 960
        self.assertEqual(scales(history), {"original": 100, "excluded": 101})
        history[-1].update(width=1120, gap=True)
        self.assertEqual(scales(history), {"original": 102, "excluded": 101})
        prior = profile("2026-01-01", history)
        self.assertTrue(prior["previous_gap"])
        self.assertEqual(prior["band"], "large")

    def test_same_decision_with_shifted_launch(self):
        a = row(2020, "large", "recover")
        b = row(2021, "small", "extend")
        stats = overlap([a, b], [dict(a, launch="earlier"), dict(b, side=-1)])
        self.assertEqual(stats, dict(common=1, added=1, removed=1, same_launch=0, changed_end=0))

    def test_standardization_drops_unmatched_and_ignores_unresolved(self):
        data = np.array([[1, 2, 0, 2], [0, 1, 1, 1], [10, 10, 0, 0]])
        self.assertAlmostEqual(float(adjusted(data)), 0.)
        rows = [row(2020, "large", "extend"), row(2020, "small", "recover"),
                row(2020, "large", "gap"), row(2020, "normal", "extend", -1)]
        result = compare(rows)
        self.assertAlmostEqual(result["raw_pp"], -50.)
        self.assertEqual(result["matched_interval"], [-100., -100.])
        self.assertEqual(result["ends"]["large_gap"], 1)
        self.assertIsNone(compare(rows[1:])["matched_pp"])
        self.assertNotIn("brier", compare(rows[2:3]))

    def test_annual_predictions_never_use_current_or_unresolved_answers(self):
        rows = [row(2019, "large", "extend"), row(2019, "normal", "recover"),
                row(2020, "large", "recover")]
        self.assertTrue(forecast(rows))
        expected = rows[-1]["scores"].copy()
        rows[-1]["end"] = "extend"
        self.assertTrue(forecast([row(2019, "small", "cutoff")]+rows))
        self.assertEqual(expected, rows[-1]["scores"])
        self.assertLess(expected["base_day"], expected["base"])
