import unittest

import numpy as np

from strategies.m1_swing_blend import MODELS, features, forecast, intervals, report


def event(date, hit, side=1, pattern=None):
    return dict(date=date, bar=date+"T08:00:00+00:00", large=hit, side=side,
                unit=100, alignment=[side, -side], pattern=pattern)


def history():
    return [event(f"2019-01-{i:02d}", i % 3 == 0, (-1)**i) for i in range(1, 21)]


class SwingBlendTest(unittest.TestCase):
    def test_missing_context_and_conflicting_indicators_do_not_veto(self):
        first = event("2020-01-02", False)
        second = event("2020-01-03", None)
        second["alignment"] = [None, None]
        rows, _ = forecast(history()+[first, second], {})
        self.assertEqual(len(rows), 2)
        self.assertEqual(rows[0]["features"]["h1_h4"], -1)
        self.assertEqual(rows[1]["features"]["h1_h4"], 0)
        self.assertEqual(rows[1]["features"]["depth"], 0)
        self.assertTrue(all(0 < p < 1 for r in rows for p in r["p"].values()))
        self.assertEqual(report(rows)["unknown"], 1)
        self.assertEqual(report(rows)["n"], 1)

    def test_distance_is_continuous_and_ignores_todays_result(self):
        day = dict(previous=125, previous_ref=100, width=100, ratio=1)
        r = event("2020-01-02", True, pattern=dict(drive=1000, pullback=618))
        x = features(r, day)
        self.assertAlmostEqual(x["near618"], 1)
        self.assertEqual(features(dict(r, large=False), dict(day, width=900, ratio=9)), x)
        r["pattern"]["pullback"] = 648
        self.assertAlmostEqual(features(r, day)["near618"], .5)
        r["pattern"]["pullback"] = 1001
        self.assertEqual(features(r, day)["near618"], 0)

    def test_forecast_unchanged_by_future_or_current_year_outcomes(self):
        first = event("2020-01-02", False)
        rows, params = forecast(history()+[first], {})
        changed, expanded = forecast(history()+[dict(first, large=True),
                                      event("2020-02-02", True), event("2021-01-02", False)], {})
        self.assertEqual(params[2020], expanded[2020])
        for key, value in rows[0]["p"].items():
            self.assertAlmostEqual(changed[0]["p"][key], value)

    def test_month_resampling_preserves_paired_scores(self):
        rows, _ = forecast(history()+[event("2020-01-02", False), event("2020-01-03", True, -1)], {})
        result = intervals(rows)
        models = report(rows)["models"]
        for name in MODELS:
            np.testing.assert_allclose(result[name], models[name]["brier"]-models["h1"]["brier"],
                                       atol=1e-14)
