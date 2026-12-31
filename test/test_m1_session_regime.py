import unittest

from strategies.m1_layer_clearance import classify
from strategies.m1_session_regime import choose, completed, state
from test_m1_intraday_wave import day_with


def band(left):
    return {"lower": left, "upper": left+100}


class RegimeTest(unittest.TestCase):
    def test_two_disjoint_moves_are_required(self):
        self.assertEqual(state([band(0), band(100)], band(200), 1), "aligned")
        self.assertEqual(state([band(0), band(100)], band(200), -1), "opposed")
        self.assertEqual(state([band(200), band(100)], band(0), -1), "aligned")
        self.assertEqual(state([band(0), band(99)], band(200), 1), "mixed")
        self.assertEqual(state([band(0), band(100)], band(0), 1), "mixed")
        self.assertEqual(state([None, band(100)], band(200), 1), "missing")

    def test_liquidation_bar_cannot_change_the_history(self):
        day = day_with([0, 0, 0, 20, 3], n=5)
        seen = completed(day)
        self.assertIsNotNone(seen)
        day.q.close[-1] += 20000
        day.q.spread[-1] += 300
        self.assertEqual(seen, completed(day))

    def test_immediate_entry_ignores_subsequent_opposing_exit_or_timeout(self):
        day = day_with([0, 0, 0, 0, 0, -1000])
        stamp = day.q.stamps[5]
        band_now = classify(day, 2, 5, 1)["live_band"]
        r = dict(k=5, side=1, band=band_now, status="opposed", at=6)
        orders = {"inside": {5: 1}, "leave": {6: -1}, "live": {15: 1}}
        hist = [band(300000), band(310000)]
        self.assertEqual(choose(day, hist, {stamp: r}, orders)[0], {5: 1, 15: 1})
        self.assertEqual(choose(day, hist[::-1], {stamp: r}, orders)[0], {6: -1, 15: 1})
        r.update(status="cutoff", at=None)
        self.assertEqual(choose(day, hist, {stamp: r}, orders)[0], {5: 1, 15: 1})
        self.assertEqual(choose(day, hist[::-1], {stamp: r}, orders)[0], {15: 1})


if __name__ == "__main__":
    unittest.main()
