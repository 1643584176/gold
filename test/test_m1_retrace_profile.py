import unittest

import numpy as np

from strategies.m1_retrace_profile import PANELS, profile, summarize
from strategies.m1_retrace_scale import forecast


class ProfileTest(unittest.TestCase):
    def test_edges_center_and_first_peak_in_both_directions(self):
        for d in (-1, 1):
            # Exclude launch, the center, out-of-band closes, and all later peak tests.
            path = 1000+d*np.array([-3, -2, -11, -10, 0, 5, 5, 10, 9, 10, 2, 0])
            result = profile(path, 1, d)
            self.assertEqual(result, dict(toward=3, away=1, density=.5, width=10,
                                          peak_index=7, group="peak"))

    def test_empty_is_distinct_from_equal(self):
        self.assertEqual(profile(np.array([20, 15, 10]), 0, 1)["group"], "empty")
        self.assertEqual(profile(np.array([0, 5, 15, 10]), 0, 1)["group"], "equal")
        self.assertEqual(profile(np.array([0, 5, 6, 15, 10]), 0, 1)["group"], "pullback")

    def test_paired_errors_and_no_unresolved_in_denominator(self):
        def case(year, group, end):
            return dict(bar=f"{year}-01-01", group=group, end=end, elapsed=10,
                        scores={k: .75 if k.endswith("_profile") else .5 for k in PANELS})
        rows = [case(2020, "peak", "recover"), case(2021, "pullback", "extend"),
                case(2021, "equal", "recover"), case(2020, "peak", "gap")]
        report = summarize(rows)
        self.assertEqual(report["difference_pp"], [100., 100.])
        self.assertEqual(report["groups"]["peak"]["gap"], 1)
        self.assertEqual(report["durations"]["dense"], dict(n=2, median=10))
        self.assertNotIn("sparse", report["durations"])
        self.assertEqual(report["brier"]["base"], .25)
        self.assertAlmostEqual(report["comparisons"]["base"]["change"], .6875/3-.25)
        self.assertEqual(report["comparisons"]["base"]["omit_year"]["2021"], -.1875)
        self.assertNotIn("brier", summarize(rows[-1:]))

    def test_added_feature_cannot_use_the_test_year_outcome(self):
        def case(year, x, end):
            return dict(bar=str(year), side=1, h1=1, h4=1, band="small", unit=100,
                        extension=400, edge=None, old=None, box=0, prior=0, trend=0,
                        density=x, end=end)
        rows = [case(2019, -1, "extend"), case(2019, 1, "recover"), case(2020, 1, "recover")]
        self.assertTrue(forecast(rows, PANELS))
        before = rows[-1]["scores"].copy()
        self.assertGreater(before["full_profile"], before["full"])
        rows[-1]["end"] = "extend"
        self.assertTrue(forecast(rows, PANELS))
        self.assertEqual(before, rows[-1]["scores"])
