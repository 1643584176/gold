import unittest
from datetime import datetime, timedelta

from strategies.m1_shock import Detector, RecoveryBook, Shock


def stamp(i):
    return (datetime(2025, 1, 1) + timedelta(minutes=i)).isoformat()


class ShockTest(unittest.TestCase):
    def test_reference_excludes_all_fifteen_shock_bars(self):
        d = Detector()
        for i in range(240):
            self.assertIsNone(d.update(stamp(i), 100, 100.01, 99.99, 100))
        for i in range(240, 254):
            self.assertIsNone(d.update(stamp(i), 100, 110, 90, 100))
        self.assertEqual(d.update(stamp(254), 100, 100, 99, 99), Shock(stamp(254), 100, 99))
        self.assertIsNone(d.update(stamp(255), 100, 100, 98, 98))

    def test_recovery_uses_close_and_next_open(self):
        b = RecoveryBook(True)
        b.observe(stamp(1), 110, 100, 100, .2, Shock(stamp(1), 110, 100))
        b.observe(stamp(2), 103, 99, 101, .2, None)
        self.assertIsNone(b.pending)
        b.observe(stamp(3), 104, 100, 103, .2, None)
        self.assertEqual(b.side, 0)
        b.execute(stamp(4), 103, 108, 100, .2)
        self.assertAlmostEqual(b.trades[0].entry, 103.25)
        self.assertAlmostEqual(b.trades[0].exit, 107.45)

    def test_wait_cancels_on_stop_target_or_missing_minute(self):
        for i, high, low in [(2, 105, 96), (2, 101, 92), (3, 101, 96)]:
            b = RecoveryBook(True)
            b.observe(stamp(1), 100, 90, 100, .2, Shock(stamp(1), 90, 100))
            b.observe(stamp(i), high, low, 97, .2, None)
            self.assertIsNone(b.watch)
            self.assertIsNone(b.pending)
