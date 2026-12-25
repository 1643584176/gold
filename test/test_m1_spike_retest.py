import unittest
from datetime import datetime, timedelta, timezone

from strategies.m1_spike_response import RECENT, simulate
from strategies.m1_spike_retest import Retest, RetestReplay, RULES


class RetestCase(unittest.TestCase):
    def setUp(self):
        self.d = Retest(2)
        self.long = {"new_extreme": ("new_extreme", 1, 95)}
        for stamp in ("1", "2"):
            self.d.update(stamp, 103, 99, 101, {}, 103, 99)

    def test_held_retest_and_later_confirmation(self):
        self.d.update("3", 110, 100, 109, self.long, 103, 99)
        first = self.d.update("4", 106, 101, 104, {}, 110, 99)
        self.assertEqual(first["first"], ("first@3", 1, 101))
        self.assertNotIn("resume", first)
        wick = self.d.update("5", 108, 103, 106, {}, 110, 99)
        self.assertNotIn("both", wick)
        result = self.d.update("6", 109, 104, 108, {}, 110, 99)
        self.assertEqual(result["resume"], ("held@3@4", 1, 101))
        self.assertEqual(result["held"], result["both"])
        self.assertIsNone(self.d.watch)

    def test_short_reclaim_or_reverse(self):
        for close, key, side, stop in ((95, "reclaimed", -1, 101), (102, "reverse", 1, 97)):
            self.d.update("3", 102, 90, 91, {"new_extreme": ("new_extreme", -1, 105)}, 103, 99)
            self.d.update("4", 101, 97, 100, {}, 103, 90)
            r = self.d.update("5", 103, 94, close, {}, 103, 90)
            self.assertEqual(r[key], (key + "@3@4", side, stop))
            self.assertEqual(r[key], r["both"])

    def test_no_inferred_retest_or_entry_after_stop(self):
        for hi, lo, close in ((102, 99, 101), (108, 95, 104)):
            self.d.update("3", 110, 100, 109, self.long, 103, 99)
            r = self.d.update("4", hi, lo, close, {}, 110, 99)
            self.assertNotIn("first", r)
            self.assertIsNone(self.d.watch)

    def test_non_spike_resets_old_watch(self):
        self.d.update("3", 110, 100, 109, self.long, 103, 99)
        self.d.update("4", 106, 101, 104, {}, 110, 99)
        r = self.d.update("5", 112, 109, 111, self.long, 110, 99)
        self.assertTrue(all(r[k] == self.long["new_extreme"] for k in RULES))
        self.assertIsNone(self.d.watch)

    def test_fill_on_next_open_only_and_no_gap_bridge(self):
        start = datetime(2026, 11, 5, 9, tzinfo=timezone.utc)
        def row(t, op, hi, lo, close):
            return ((start + timedelta(minutes=t)).isoformat(), op, hi, lo, close, 1, 20, 0)
        bars = [row(i, 100, 101, 99, 100) for i in range(34)]
        bars += [row(34, 100, 111, 100, 110), row(35, 109, 109, 100.5, 103)]
        for i in (36, 37):
            tail = [row(i, 103, 110, 102, 109.5), row(i+1, 109, 110, 108, 109)]
            paths = simulate(bars + tail, (RECENT,), rules=RULES, detector=Retest,
                             replay=RetestReplay)[RECENT]
            books = {p.label: p.accounts[-1].book for p in paths if not p.stress}
            self.assertEqual(books["resume"].side, int(i == 36))
            self.assertFalse(books["skip"].side)
            if i == 36:
                self.assertEqual(books["resume"].opened, tail[-1][0])

    def test_lost_level_waits_for_next_open(self):
        p = RetestReplay("lost_test", False, RECENT)
        def quote(i, op, close):
            return (f"2026-11-05T09:0{i}:00+00:00", op, 110, 101, close, .20, .20)
        p.process(quote(0, 105, 108), ("held@a@b", 1, 99, 106), (110, 99), False)
        p.process(quote(1, 108, 105), None, (110, 99), False)
        book = p.accounts[-1].book
        self.assertEqual(book.side, 1)
        self.assertTrue(p.exit_next)
        p.process(quote(2, 104, 106), None, (110, 99), False)
        self.assertEqual(book.trades[0].exit, 103.95)

    def test_protect_never_uses_current_bar_retroactively(self):
        for stress in (False, True):
            p = RetestReplay("protect", stress, RECENT)
            for i, candle in enumerate(((103, 105, 98, 99), (100, 101, 92, 93), (96, 101, 95, 100))):
                quote = (f"2026-11-05T09:0{i}:00+00:00", *candle, .20, .20)
                signal = ("reclaimed@a@b", -1, 105) if not i else None
                p.process(quote, signal, (110, 90), False)
                if i == 1:
                    self.assertEqual(p.accounts[-1].book.side, -1)
            self.assertEqual(len(p.accounts[-1].book.trades), 1)
            self.assertEqual(p.net, 0)
