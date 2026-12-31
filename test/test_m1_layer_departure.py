import unittest

from strategies.m1_departure_dependency import masks
from strategies.m1_layer_clearance import classify
from strategies.m1_layer_departure import access, departure, observe, schedule
from strategies.m1_market import prefix
from strategies.m1_shift_timing import plan
from test_m1_intraday_wave import day_with


BAND = dict(lower=319900, upper=320100)


def inside(side=1):
    return "prior", side, "inside", BAND


class DepartureTest(unittest.TestCase):
    def test_first_exit_consumes_signal_even_when_next_bar_reverses(self):
        day = day_with([0, -100, 99, -101, 101, 120])
        orders, records = schedule(day, {1: inside()})
        self.assertEqual(orders["now"], {1: 1})
        self.assertEqual(orders["same"], {})
        self.assertEqual(orders["first"], {4: -1})
        self.assertEqual(orders["opposed"], {4: -1})
        self.assertEqual(records[day.q.stamps[1]]["delay"], 3)
        self.assertEqual(departure(prefix(day, 3), 1, 1, BAND, {1}), ("pending", None))
        self.assertEqual(departure(prefix(day, 4), 1, 1, BAND, {1}), ("opposed", 4))

    def test_upper_edge_is_outside_and_wicks_cannot_trigger(self):
        day = day_with([0, 95, -99, 100, 101])
        self.assertGreater(day.q.high[1], BAND["upper"])
        self.assertLess(day.q.low[2], BAND["lower"])
        orders, _ = schedule(day, {1: inside()})
        self.assertEqual(orders["same"], {4: 1})
        self.assertEqual(orders["forward"], orders["first"])
        self.assertEqual(orders["opposed"], {})

    def test_new_confirmation_wins_even_on_same_close_as_an_exit(self):
        day = day_with([0, 100, 200])
        signals = {1: inside(), 2: ("rise", -1, "clear", BAND)}
        orders, rows = schedule(day, signals)
        self.assertEqual(rows[day.q.stamps[1]]["status"], "replaced")
        self.assertEqual(orders["leave"], {})
        self.assertEqual(orders["live"], {2: -1})
        self.assertEqual(orders["first"], orders["live"])
        self.assertEqual(orders["now"], {1: 1, 2: -1})

    def test_missing_region_cancels_without_generating_any_trade(self):
        day = day_with([0, 30, 200])
        signals = {1: inside(), 2: ("rise", 1, "missing", None)}
        orders, _ = schedule(day, signals)
        self.assertEqual(orders["now"], {1: 1})
        self.assertEqual(orders["first"], {})

    def test_gap_on_entry_or_during_wait_and_no_open_at_cutoff(self):
        for j in (2, 3):
            day = day_with([0, 10, 150, 160])
            day.times[j:] += 1
            self.assertEqual(departure(day, 1, 1, BAND, {1})[0], "gap")
        day = day_with([0, 10, 150, 160], n=4)
        self.assertEqual(departure(day, 1, 1, BAND, {1}), ("cutoff", None))
        self.assertEqual(schedule(day, {1: inside()})[0]["first"], {})

    def test_frozen_band_is_checked_against_the_arming_prefix(self):
        day = day_with([0, 0, 0, 1, 0, 500, 501])
        row = classify(day, 2, 5, 1)
        events = {day.q.stamps[5]: {"prior": row}}
        self.assertEqual(observe(day, events)[0]["first"], {6: 1})
        row["live_band"]["upper"] += 1
        self.assertIsNone(observe(day, events))

    def test_later_order_pays_current_spread_and_sets_its_own_stop(self):
        day = day_with([0, 20, 105, 210, 0])
        day.q.spread[2] = 57
        orders, _ = schedule(day, {1: inside()})
        before = plan(day, (), orders["now"], True)[2]["full"][day.q.stamps[1]]
        after = plan(day, (), orders["same"], True)[2]["full"][day.q.stamps[3]]
        self.assertEqual((before[1], after[1]), (320050, 320277))
        self.assertNotEqual(before[2], after[2])

    def test_cost_is_direction_adjusted_only_when_both_fills_agree(self):
        day = day_with([0, -120, -150])
        _, records = schedule(day, {1: inside(-1)})
        s, k = day.q.stamps[1:3]
        days = {day.date: dict(events=records, plans={"solo_first": {"eligible": [k]}})}
        early = {s: dict(side=-1, price=320000, pnl=10)}
        late = {k: dict(side=-1, price=319900, pnl=-40)}
        row = access("solo_first", days, [], late, early)[s]
        self.assertEqual(row["price_cost"], 100)
        early[s]["side"] = 1
        self.assertNotIn("price_cost", access("solo_first", days, [], late, early)[s])
        prev = dict(entry=s, exit=k, side=1)
        row = access("solo_first", days, [prev], {}, early)[s]
        self.assertEqual(row["access"], "original_or_micro")
        self.assertTrue(row["conflict"])
        self.assertFalse(row["held_at_trigger"])

    def test_audit_omits_an_open_without_removing_the_outside_control(self):
        day = day_with([0, -120, -150, 250, 260])
        signals = {1: inside(), 4: ("prior", 1, "clear", BAND)}
        orders, _ = schedule(day, signals)
        audit = masks(day, orders, [day.q.stamps[2], "2026-01-13T01:04:00+00:00"])
        self.assertEqual(audit["drop0"], {4: 1})
        self.assertEqual(audit["keep0"], {2: -1, 4: 1})
        self.assertEqual(audit["drop1"], orders["first"])
        self.assertEqual(audit["keep1"], orders["live"])
        self.assertIsNone(masks(day, orders, [day.q.stamps[4]]))


if __name__ == "__main__":
    unittest.main()
