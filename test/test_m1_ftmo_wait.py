import unittest
from datetime import datetime, timedelta, timezone

from strategies.m1_ftmo_wait import EMPTY, Watch, simulate


START = datetime(2026, 1, 5, 6, tzinfo=timezone.utc)
M = timedelta(minutes=1)


def update(watch, i, side=1, signal=None, touch=False, ready=True):
    price = 100 + side
    return watch.update(START + i * M, max(price, 100) if touch else price,
                        min(price, 100) if touch else price, price, signal, ready)


class WaitTest(unittest.TestCase):
    def test_hold_and_retest_can_confirm_separately_for_both_sides(self):
        for d in (1, -1):
            w = Watch()
            self.assertEqual(update(w, 0, d, (d, "trend", 100)), ((d, "trend"), EMPTY, EMPTY, EMPTY))
            self.assertEqual(update(w, 1, d), (EMPTY,) * 4)
            self.assertEqual(update(w, 2, d)[2:], ((d, "held"), EMPTY))
            self.assertEqual(update(w, 3, d, touch=True)[2:], (EMPTY, (d, "retested")))
            self.assertEqual(update(w, 4, d, touch=True), (EMPTY,) * 4)

    def test_back_inside_invalidates_hold_and_fifth_minute_is_last_retest(self):
        w = Watch()
        update(w, 0, signal=(1, "fast", 100))
        update(w, 1, -1)
        for i in range(2, 5):
            self.assertEqual(update(w, i), (EMPTY,) * 4)
        self.assertEqual(update(w, 5, touch=True)[3], (1, "retested"))
        self.assertEqual(update(w, 6, touch=True), (EMPTY,) * 4)

    def test_new_signal_gap_or_cutoff_cancels_watch(self):
        for action in ("replace", "gap", "cutoff"):
            w = Watch()
            update(w, 0, signal=(1, "fast", 100))
            if action == "replace":
                self.assertEqual(update(w, 1, signal=(-1, "rejection", None)), ((-1, "rejection"),) * 4)
            elif action == "cutoff":
                update(w, 1, ready=False)
            self.assertEqual(update(w, 2, touch=True), (EMPTY,) * 4)
            self.assertIsNone(w.origin)

    def test_confirmation_log_uses_utc_during_summer(self):
        from strategies.m1_ftmo import PRAGUE
        w = Watch()
        origin = START.replace(month=7)
        for i in range(3):
            w.update((origin + i * M).astimezone(PRAGUE), 102, 101, 101,
                     (1, "trend", 100) if not i else None, True)
        self.assertEqual(w.events[0][:2], (origin.isoformat(), (origin + 2 * M).isoformat()))

    def test_fill_waits_for_open_after_confirming_close(self):
        bars = [((START + i * M).isoformat(), 100, 101, 99, 100, 20, 20, 0) for i in range(180)]
        for i in range(180, 184):
            p = 103 if i < 183 else 104
            bars.append(((START + i * M).isoformat(), p, p + 1, p - 1, p, 20, 20, 0))
        signals = {bars[180][0]: (1, "trend", 101)}
        before, _ = simulate(bars[:-1], signals, start="2026-01-05")
        book = before[2].chain.accounts[0].book
        self.assertFalse(book.side)
        self.assertEqual(book.pending[0], bars[182][0])
        after, _ = simulate(bars, signals, start="2026-01-05")
        self.assertAlmostEqual(after[2].chain.accounts[0].book.entry, 104.25)
        self.assertFalse(after[1].chain.accounts[0].book.side)
        self.assertFalse(after[3].chain.accounts[0].book.side)
