import unittest

import numpy as np

from strategies.m1_swing_retrace import boundary, inputs, predict, previous_range, resolve, setups


def path(side=1):
    close = 1000+side*np.array([0, 10, 20, 10, 5, 15, 55, 45, 35, 55])
    return np.r_[close[0], close[:-1]], close, np.arange(len(close))


class RetraceTest(unittest.TestCase):
    def test_first_reversal_and_mirrored_trend(self):
        for side in (-1, 1):
            op, close, t = path(side)
            e, = setups(op, close, t, 10)
            self.assertEqual((e["i"], e["b"], e["extension"]), (5, 7, 40))
            self.assertEqual((e["trend"], e["prior"], e["side"]), (1, 1, side))
            self.assertEqual(list(setups(op[:8], close[:8], t[:8], 10)), [e])
            self.assertEqual(list(setups(op[:7], close[:7], t[:7], 10)), [])
            self.assertEqual(resolve(op, close, e, "cutoff")["end"], "extend")
            op[8] -= side
            result = resolve(op, close, e, "cutoff")
            self.assertEqual((result["distance"], result["elapsed"], result["end"]),
                             (11, 2, "recover"))

    def test_no_open_equal_open_and_missing_minutes(self):
        op, close, t = path()
        e, = setups(op, close, t, 10)
        self.assertEqual(resolve(op[:8], close[:8], e, "gap")["end"], "no_open")
        op[8] = e["peak"]
        self.assertEqual(resolve(op, close, e, "cutoff")["end"], "past_peak")
        op[8] = 1044
        for reason in ("cutoff", "gap"):
            self.assertEqual(resolve(op[:9], close[:9], e, reason)["end"], reason)

    def test_previous_extreme_and_box_do_not_duplicate_evidence(self):
        self.assertEqual(boundary(95, 110, 105, 100, 1), 1)
        self.assertEqual(boundary(95, 110, 105, 106, 1), -1)
        self.assertEqual(boundary(95, 110, 105, 105, 1), -1)
        self.assertEqual(boundary(95, 110, 105, 90, 1), 0)
        self.assertEqual(boundary(95, 110, 105, 110, 1), 0)
        e, = setups(*path(), 10)
        e.update(edge=e["old"], box=1)
        self.assertEqual(inputs(e)["box"], 0)
        self.assertEqual(e["box"], 1)

    def test_no_same_year_labels_and_unknowns_excluded(self):
        e, = setups(*path(), 10)
        rows = [dict(e, h1=1, h4=-1, vol=0, band="large", bar=year+"-01-02", end=result)
                for year, result in (("2019", "recover"), ("2019", "extend"),
                                     ("2020", "gap"), ("2020", "recover"))]
        self.assertTrue(predict(rows))
        prior = rows[-1]["p"].copy()
        rows[-1]["end"] = "extend"
        self.assertTrue(predict(rows))
        self.assertEqual(rows[-1]["p"], prior)
        self.assertNotIn("difference_pp", previous_range(rows))
        rows[-1]["band"] = "small"
        self.assertEqual(previous_range(rows)["difference_pp"], [50., 50.])
