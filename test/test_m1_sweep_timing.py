import unittest
from unittest.mock import patch

import numpy as np

from strategies.m1_market import Day, QuoteBlock, prefix
from strategies.m1_setup import entries


def price_path():
    values = np.array([99, 102, 106, 109, 107, 108, 111, 114, 121, 122, 123, 126, 125])
    q = QuoteBlock(list(range(len(values))), values.copy(), values+1, values-1,
                   values.copy(), np.full(len(values), 20))
    q.low[9] = 120
    return Day("2021-03-03", q, np.arange(360, 360+len(values)), 12, 12)


class SweepTimingTests(unittest.TestCase):
    @patch("strategies.m1_setup.swing_levels", return_value=(0, -1, 100, 120))
    def test_closed_bars_and_no_need_for_later_break(self, _):
        day = price_path()
        slots = entries(day, 12, detail=True)
        self.assertEqual((slots["recover"], slots["escape"], slots["above_crest"],
                          slots["break"], slots["hold"]), (2, 3, 7, 9, 10))
        for name, i in slots.items():
            self.assertEqual(entries(prefix(day, i), 12, detail=True)[name], i)
            self.assertNotIn(name, entries(prefix(day, i-1), 12, detail=True))
        day.q.low[7] = 90
        earlier = entries(day, 12, detail=True)
        self.assertEqual(earlier["above_crest"], 7)
        self.assertNotIn("break", earlier)

    @patch("strategies.m1_setup.swing_levels", return_value=(0, -1, 100, 120))
    def test_pullback_boundary_includes_confirmation_low(self, _):
        day = price_path()
        day.q.low[6] = 102
        self.assertIn("above_crest", entries(day, 12, detail=True))
        day.q.low[6] = 101
        self.assertIn("below_crest", entries(day, 12, detail=True))
        day.q.low[6] = 99
        self.assertNotIn("crest", entries(day, 12, detail=True))

    @patch("strategies.m1_setup.swing_levels", return_value=(0, -1, 100, 120))
    def test_exit_from_range_or_missing_quote_invalidates_pending_entry(self, _):
        day = price_path()
        day.times[7:] += 1
        self.assertNotIn("crest", entries(day, 12, detail=True))
        day = price_path()
        day.q.high[0] = 121
        self.assertFalse(entries(day, 12))

    @patch("strategies.m1_setup.swing_levels", return_value=(0, 1, 200, 180))
    def test_short_is_mirrored(self, _):
        day = price_path()
        q = day.q
        day = day._replace(q=q._replace(op=300-q.op, high=300-q.low, low=300-q.high,
                                         close=300-q.close))
        slots = entries(day, 12, -1, detail=True)
        self.assertEqual((slots["recover"], slots["above_crest"], slots["hold"]), (2, 7, 10))
        self.assertFalse(entries(day, 12, 1))
