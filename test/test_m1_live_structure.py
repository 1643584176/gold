import unittest

import numpy as np

from strategies.m1_execution import order
from strategies.m1_live_structure import opposite, rebuild, stream, track
from strategies.m1_market import Day, QuoteBlock, prefix


def path(values):
    p = np.array(values)*100+300000
    labels = [str(i) for i in range(len(p))]
    return Day("test", QuoteBlock(labels, p, p, p, p, np.full(len(p), 20)),
               np.arange(len(p))+360, len(p)-1, labels[-1])


class LiveStructureTest(unittest.TestCase):
    def test_pullback_needs_a_break_and_only_confirmed_prices_count(self):
        for side in (-1, 1):
            prices = [side*p for p in (100, 110, 105, 109, 110, 115, 108, 105)]
            result = track(prices, list(range(len(prices))), 4)
            self.assertEqual(result[:5], [None]*5)
            self.assertEqual(result[5], (side, side*105, side*110, 5))
            self.assertEqual(result[6], result[5])
            self.assertIsNone(result[7])
            for i in range(len(prices)):
                self.assertEqual(result[:i], track(prices[:i], list(range(i)), 4))

    def test_gap_and_lower_second_low_cannot_confirm_up(self):
        self.assertFalse(any(track([100, 110, 95, 115], [0, 1, 2, 3], 4)))
        self.assertFalse(any(track([100, 110, 105, 115], [0, 1, 2, 5], 4)))

    def test_close_next_open_and_wait_for_independent_new_pattern(self):
        d = path([7, 10, 4, 8, 3, 4, 1, 7, 2, 8, 9, 10])
        states = stream(d, 1, 400)
        trade = order(d, 2, 1)
        self.assertEqual(opposite(states, d.times, trade), 5)
        self.assertEqual(stream(prefix(d, 5), 1, 400), states[:5])
        seq, notes = rebuild(d, (), trade, states, 400)
        self.assertTrue(notes[0]["cut"])
        self.assertEqual(seq[0][4], 5)
        self.assertEqual(seq[1][:2], (10, 1))
        self.assertIsNone(opposite(states, d.times, (*trade[:4], 4)))
        d.times[5:] += 1
        self.assertIsNone(opposite(states, d.times, trade))
