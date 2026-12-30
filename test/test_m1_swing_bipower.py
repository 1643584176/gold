import unittest
from itertools import permutations

import numpy as np

from strategies.m1_swing_bipower import BASE, analyze, intervals, matched, predict, rates, variation


def example(value, result, year="2020", steps=3):
    features = dict.fromkeys(BASE, 1)
    features.update(steps=steps, single=int(steps == 1), inverse_steps=1/steps,
                    adjacent=value, expected=.25, excess=value-.25)
    return dict(bar=year+"-01", side=1, before=10, travel=10, features=features, large=result,
                end="cutoff" if result is None else "target" if result else "reversal",
                p={"efficiency": .1})


class SwingBipowerTest(unittest.TestCase):
    def test_exact_permutation_mean_and_reversed_path(self):
        increments = [.02, -.01, 0, .006]
        paths = [variation(100*np.exp(np.cumsum([0, *p]))) for p in permutations(increments)]
        self.assertAlmostEqual(paths[0]["expected"], np.mean([p["adjacent"] for p in paths]))
        self.assertAlmostEqual(paths[0]["adjacent"], paths[-1]["adjacent"])
        self.assertAlmostEqual(np.mean([p["excess"] for p in paths]), 0)

    def test_identical_magnitudes_different_order(self):
        a = variation(np.array([100, 110, 121, 121]))
        b = variation(np.array([100, 110, 110, 121]))
        self.assertAlmostEqual(a["expected"], b["expected"])
        self.assertAlmostEqual(a["adjacent"], .5)
        self.assertEqual(b["adjacent"], 0)

    def test_single_move_flat_and_invalid(self):
        for prices in ([11], [12, 12], [0, 2]):
            self.assertIsNone(variation(np.array(prices)))
        x = variation(np.array([110, 100]))
        self.assertEqual((x["single"], x["adjacent"], x["expected"]), (1, 0, 0))
        counts = rates([example(0, True, steps=1), example(0, False)])
        self.assertEqual(counts["single"]["target"], 1)
        self.assertEqual(counts["0"]["reversal"], 1)

    def test_match_before_dropping_pending_and_exclude_ties(self):
        rows = [example(.1, None), example(.2, True), example(.3, False), example(.4, True),
                example(.4, False, steps=5), example(.4, True, steps=5)]
        self.assertEqual(matched(rows), dict(pairs=2, known=1, lower=1, higher=0))

    def test_training_has_no_current_year_labels(self):
        train = [example(.2, True, "2019"), example(.6, False, "2019")]
        rows = [example(.3, None), example(.7, False)]
        self.assertTrue(predict(train+rows))
        original = [r["p"].copy() for r in rows]
        for r in rows:
            r["large"] = True
        self.assertTrue(predict(train+rows))
        self.assertEqual(original, [r["p"] for r in rows])
        self.assertEqual(intervals([], ["2020-01"]), {})

    def test_refit_removes_single_steps_from_training_and_scoring(self):
        rows = [example(.2, True, "2019"), example(.6, False, "2019"),
                example(0, True, "2019", 1), example(.3, True), example(0, False, steps=1)]
        for i, r in enumerate(rows):
            r["daily_first"] = i in (0, 3)
        out = analyze(rows)
        self.assertEqual(out["all"]["scores"]["n"], 2)
        self.assertEqual(out["refit_multi"]["scores"]["n"], 1)
        self.assertEqual(out["refit_coefficients"][2020]["control"]["single"], 0.)
        self.assertNotEqual(out["coefficients"][2020]["control"]["single"], 0.)
        self.assertEqual(rows[3]["p"]["efficiency"], .1)
