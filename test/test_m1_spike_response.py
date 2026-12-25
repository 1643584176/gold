import unittest
from datetime import datetime, timedelta, timezone

from strategies.m1_spike_response import RECENT, Response, simulate


class SpikeTest(unittest.TestCase):
    def setUp(self):
        self.check = Response(2)
        for t in ("a", "b"):
            self.check.update(t, 102, 98, 100, {}, None, None)
        self.buy = {"new_extreme": ("new_extreme", 1, 95)}

    def test_equal_range_keeps_baseline(self):
        orders = self.check.update("c", 104, 100, 103, self.buy, 102, 98)
        self.assertEqual(orders["skip"], orders["wait"])
        self.assertEqual(orders["skip"], orders["new_extreme"])

    def test_wait_for_later_close_not_wick(self):
        orders = self.check.update("c", 108, 100, 106, self.buy, 102, 98)
        self.assertEqual(orders, {"new_extreme": ("spike", 1, 95)})
        self.assertFalse(self.check.update("d", 109, 106, 107, {}, 108, 98))
        self.assertEqual(self.check.update("e", 110, 106, 109, {}, 109, 98),
                         {"wait": ("confirmed@c", 1, 95)})
        self.assertIsNone(self.check.pending)

    def test_short_failure_and_two_sided_wick(self):
        self.check.update("c", 100, 92, 93, {"new_extreme": ("new_extreme", -1, 105)}, 102, 98)
        self.assertEqual(self.check.update("d", 102, 97, 101, {}, 102, 92),
                         {"failed": ("failed@c", 1, 92)})
        self.assertFalse(self.check.update("e", 103, 91, 100, {}, 102, 92))
        self.assertEqual(self.check.update("f", 117, 99, 100, {}, 103, 91),
                         {"fade": ("fade", -1, 117)})

    def test_next_open_and_cancel_confirmation_on_gap(self):
        start = datetime(2026, 11, 5, 9, tzinfo=timezone.utc)
        def row(i, op, high, low, close):
            return ((start + timedelta(minutes=i)).isoformat(), op, high, low, close, 1, 20, 0)
        rows = [row(i, 100, 101, 99, 100) for i in range(34)]
        rows += [row(34, 100, 111, 100, 110), row(35, 110, 111, 108, 110)]
        for i in (36, 37):
            tail = [row(i, 110, 113, 109, 112), row(i+1, 112, 114, 111, 113)]
            paths = simulate(rows + tail, (RECENT,))[RECENT]
            books = {p.label: p.accounts[-1].book for p in paths if not p.stress}
            self.assertEqual(books["new_extreme"].opened, rows[-1][0])
            self.assertFalse(books["skip"].side)
            self.assertEqual(books["wait"].side, int(i == 36))
            if i == 36:
                self.assertEqual(books["wait"].opened, tail[-1][0])
