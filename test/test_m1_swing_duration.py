import unittest

import numpy as np

from strategies.m1_market import parse_start
from strategies.m1_swing_blend import sigmoid
from strategies.m1_swing_duration import MODELS, clock, evaluate, fit_sample, labels, prepare, stable_fit


def sample(stamp, end, steps=2):
    keys = ("side", "first", "h1", "h4", "efficiency", "vol")
    f = dict.fromkeys(keys, 1)
    f.update(clock(stamp), inverse_steps=1/steps, single=int(steps == 1))
    return dict(bar=stamp, side=1, steps=steps, daily_first=True, end=end, labels=labels(end),
                features=f, predictions={})


class SwingDurationTest(unittest.TestCase):
    def test_rare_separated_outcome_satisfies_original_ridge_gradient(self):
        x = np.ones((10000, 2))
        x[400:, 1] = 0
        y = x[:, 1]
        beta = stable_fit(x, y)
        self.assertIsNotNone(beta)
        gradient = x.T@(sigmoid(x@beta)-y)+[0, 20*beta[1]]
        np.testing.assert_allclose(gradient, 0, atol=1e-7)

    def test_clock_uses_confirmation_close_and_project_deadlines(self):
        self.assertEqual(clock("2026-03-02T21:29")["remaining"], 0)
        self.assertEqual(clock("2026-03-06T19:43")["remaining"], 1)
        self.assertEqual(clock("2026-03-02T05:59")["sin1"], 1.)
        self.assertEqual(clock("2026-03-02T00:59+01:00")["cos1"], 1.)

    def test_only_public_announcements_override_holiday_fallback(self):
        periods = (tuple(map(parse_start, ("2026-01-19T12:00", "2026-01-19T19:30",
                                          "2026-01-20T00:00"))),)
        self.assertEqual(clock("2026-01-19T11:58", periods)["cutoff"], 15*60+45)
        self.assertEqual(clock("2026-01-19T11:59", periods)["cutoff"], 19*60+15)
        self.assertEqual(clock("2026-01-19T11:58", periods), clock("2026-01-19T11:58", ()))
        self.assertEqual(clock("2026-01-19T11:59", ())["cutoff"], 15*60+45)

    def test_unresolved_is_not_a_reversal(self):
        for k in ("gap", "cutoff"):
            self.assertEqual(labels(k), dict(resolved=None, observed=False, unresolved=True))
        self.assertEqual(labels("reversal"), dict(resolved=False, observed=False, unresolved=False))
        self.assertEqual(labels("target"), dict(resolved=True, observed=True, unresolved=False))
        self.assertIsNone(labels("missing"))

    def test_score_denominators_and_empty_month(self):
        rows = [sample(f"2020-01-02T08:0{i}", end) for i, end in enumerate(
            ("target", "reversal", "cutoff", "gap"))]
        for target, n in (("resolved", 2), ("observed", 4), ("unresolved", 4)):
            for r in rows:
                r["predictions"][target] = dict.fromkeys(MODELS, .25)
            scores = evaluate(rows, target, ["2020-01", "2020-02"])
            self.assertEqual(scores["n"], n)
            self.assertEqual(scores["changes"]["after_clock"]["interval"], [0., 0.])
        self.assertEqual(evaluate(rows[2:], "resolved", ["2020-01"]), dict(n=0))

    def test_frozen_alignment_and_truncated_history(self):
        old = sample("2020-01-02T08:02", "gap")
        old.update(pivot="2020-01-02T08:00", large=None, before=10, travel=10, unit=10)
        old["features"]["steps"] = 2
        self.assertEqual(prepare([old], [old])[0]["steps"], 2)
        self.assertIsNone(prepare([old], [dict(old, end="cutoff")]))
        self.assertIsNone(prepare([dict(old, pivot="2020-01-02T07:59")], [old]))

    def test_current_outcomes_cannot_change_forecasts(self):
        rows = [sample(f"{y}-01-02T09:0{k}", end, k+1) for y in (2019, 2020)
                for k, end in enumerate(("target", "reversal", "cutoff"))]
        self.assertTrue(fit_sample(rows))
        before = [r["predictions"].copy() for r in rows[3:]]
        for r in rows[3:]:
            r["labels"] = labels("gap")
        self.assertTrue(fit_sample(rows))
        self.assertEqual(before, [r["predictions"] for r in rows[3:]])
