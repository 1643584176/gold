import unittest
from datetime import datetime, timedelta, timezone

from strategies.m1_pressure import Pressure, PressureReplay, RULES, simulate
from strategies.m1_pressure_windows import Windows
from strategies.m1_spike_response import RECENT


# After 110, the two lows are 100 and 102 with an intervening high of 106.
LEAD = [(110, 105, 107), (107, 103, 104), (104, 100, 101),
        (106, 104, 105), (105, 102, 103)]


def feed(detector, prices, side=1, spread=.20):
    r = []
    for h, l, c in prices:
        if side < 0:
            h, l, c = 210 - l, 210 - h, 210 - c
        r.append(detector.update("bar", h, l, c, {}, 110, 100, spread))
    return r


class PressureTest(unittest.TestCase):
    def test_signal_before_cross_and_only_after_confirmed_low(self):
        for d in (1, -1):
            p = Pressure(window=3)
            self.assertFalse(any(row.get("early") for row in feed(p, LEAD, d)))
            signal = feed(p, [(107, 104, 107)], d)[0]
            self.assertEqual(signal["early"][1:], (d, 102 if d > 0 else 108, 110 if d > 0 else 100))
            self.assertEqual(signal["near"], signal["early"])
            self.assertNotIn("after", signal)
            self.assertNotIn("early", feed(p, [(109, 105, 108)], d)[0])
            after = feed(p, [(111, 106, 110.5)], d)[0]
            self.assertEqual(after["after"][1:], signal["early"][1:])

    def test_no_early_signal_if_too_wide_at_level_or_expensive(self):
        for last, spread in [((109, 103, 108), .20), ((110, 107, 108), .20),
                             ((107, 104, 107), .50), ((107, 104, 106), .20)]:
            p = Pressure(window=3)
            self.assertNotIn("early", feed(p, LEAD + [last], spread=spread)[-1])

    def test_edge_distance_and_stop_invalidation(self):
        p = Pressure(window=3)
        signal = feed(p, [(115, 105, 110), *LEAD[1:], (107, 104, 107)])[-1]
        self.assertIn("room", signal)
        self.assertNotIn("near", signal)
        self.assertNotIn("after", feed(p, [(116, 101, 116)])[0])

    def test_fill_precedes_edge_and_never_bridges_gap(self):
        start = datetime(2026, 11, 5, 10, tzinfo=timezone.utc)
        def row(i, h, l, c, op=None):
            return ((start + timedelta(minutes=i)).isoformat(), c if op is None else op, h, l, c, 1, 20, 0)
        bars = [row(i, 105, 101, 104) for i in range(30)]
        bars += [row(i, *v) for i, v in enumerate(LEAD + [(107, 104, 107)], 30)]
        for i, op, filled in ((36, 107, True), (36, 109.8, False), (37, 107, False)):
            result = simulate(bars + [row(i, 111, 105, 110, op)], (RECENT,), rules=RULES,
                              detector=Pressure, replay=PressureReplay)
            books = {p.label: p.accounts[-1].book for p in result[RECENT] if not p.stress}
            self.assertEqual(bool(books["near"].side), filled)
            if filled:
                self.assertEqual(books["near"].entry, 107.25)
                self.assertEqual(books["near"].when, bars[-1][0])

    def test_independent_starts_and_calendar_boundaries(self):
        w = Windows("skip_near", False, "2026-11-05")
        def step(stamp, price, signal=None, force=False):
            quote = (stamp + ":00+00:00", price, price + 1, price - 1, price, .20, .20)
            w.process(quote, signal, (120, 90), force)
        step("2026-11-05T15:43", 100, ("early@110.00", 1, 95, 110))
        step("2026-11-05T15:44", 100)
        step("2026-11-05T15:45", 103, force=True)
        step("2026-11-12T15:43", 100, ("early@110.00", 1, 95, 110))
        self.assertEqual(w.results[0][:2], ("2026-11-05", 7))
        self.assertEqual(w.results[0][4:6], (54, 54))
        step("2026-11-12T15:44", 100)
        step("2026-11-12T15:45", 98, force=True)
        step("2026-11-19T09:00", 100)
        rows = {(r[0], r[1]): r for r in w.results}
        self.assertEqual(rows["2026-11-05", 14][4:6], (54, 8))
        self.assertEqual(rows["2026-11-07", 7][4:6], (0, -46))
