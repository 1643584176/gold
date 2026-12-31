import unittest
from itertools import combinations_with_replacement

import numpy as np

from strategies.m1_intraday_density import densest, inspect, zone
from strategies.m1_intraday_overhead import context as overhead_context, overhead, price_pair
from strategies.m1_intraday_profile import context, location
from strategies.m1_market import prefix
from test_m1_intraday_wave import day_with


class ProfileTest(unittest.TestCase):
    def test_frequency_excludes_trigger_and_preserves_ties(self):
        d = day_with([0, 0, 900, 900, 920])
        self.assertEqual(location(d, 4)["kind"], "tie")
        self.assertEqual(location(d, 4)["count"], 2)
        self.assertEqual(location(d, 1)["kind"], "sparse")
        self.assertEqual(location(d, 4), location(prefix(d, 5), 4))

    def test_first_touch_only_and_opposite_expansion_cancels(self):
        d = day_with([0, 0, 0, 510, 530, 560, 540, 550])
        d.q.low[5] = d.q.low[6] = 320160
        ev = [(4, "expand", 1)]
        selected, _ = context(d, ev)
        self.assertEqual(selected["launch"], [4])
        self.assertEqual(selected["retest"], [6])
        self.assertEqual(context(prefix(d, 5), ev)[0]["retest"], [])
        self.assertEqual(context(d, ev+[(5, "expand", -1)])[0]["retest"], [])
        d.q.low[5] = 319000
        self.assertEqual(context(d, ev)[0]["retest"], [])

    def test_quote_gap_breaks_departure_and_pending_retest(self):
        d = day_with([0, 0, 0, 510, 550, 610])
        d.times[3:] += 1
        self.assertEqual(location(d, 3)["kind"], "gap")
        d = day_with([0, 0, 0, 510, 550, 610])
        d.times[5:] += 1
        d.q.low[5] = 320050
        self.assertEqual(context(d, [(4, "expand", 1)])[0]["retest"], [])


class SlidingZoneTest(unittest.TestCase):
    def test_all_maximizers_match_brute_force_including_duplicates(self):
        for sample in combinations_with_replacement(range(-2, 4), 4):
            for w in range(1, 6):
                counts = {a: sum(a <= x < a+w for x in sample)
                          for a in range(min(sample)-w+1, max(sample)+1)}
                count, spans = densest(np.array(sample), w)
                self.assertEqual(count, max(counts.values()))
                self.assertEqual({k for a, b in spans for k in range(a, b+1)},
                                 {a for a, n in counts.items() if n == count})

    def test_consensus_requires_all_maximizing_boundaries(self):
        for tail, label in (([630], "launch"), ([500, 630], "fringe"),
                            ([950, 1100], "extended"), ([790, 960], "ambiguous")):
            arr = [0, 380]*3+tail
            self.assertEqual(zone(day_with(arr), len(arr)-1)["kind"], label)
        self.assertEqual(zone(day_with([0, 10, 1000, 1010, 1300]), 4)["kind"], "tie")
        self.assertEqual(zone(day_with([0, 800, 1600]), 2)["kind"], "sparse")

    def test_density_retest_waits_for_closed_bar_and_never_rearms(self):
        d = day_with([0, 380]*3+[500, 630, 520, 580, 610])
        d.q.low[8:10] = 320320
        events = [(8, "expand", 1)]
        self.assertNotIn("retest", inspect(prefix(d, 8), events)[8])
        self.assertEqual(inspect(prefix(d, 9), events)[8]["retest"], 9)
        self.assertEqual(inspect(d, events)[8]["retest"], 9)
        d.q.low[8] = 320395
        self.assertNotIn("retest", inspect(d, events)[8])

    def test_migration_needs_previous_completed_zone_without_a_gap(self):
        d = day_with([0, 380]*2+[-700]+[1200, 1580]*4+[1820, 1950])
        ev = [(5, "expand", -1), (15, "expand", 1)]
        self.assertTrue(inspect(d, ev)[15]["migrated"])
        d.times[8:] += 1
        self.assertNotIn("migrated", inspect(d, ev)[15])


class OverheadTest(unittest.TestCase):
    def test_one_dollar_is_inside_tolerance_and_future_is_ignored(self):
        for x, group, accept in ((630, "fresh", False), (730, "revisit", False), (731, "revisit", True)):
            d = day_with([x]+[0, 380]*4+[500, 630, 2000])
            r = overhead(d, 10)
            self.assertEqual(r["kind"], group)
            self.assertEqual(overhead(prefix(d, 11), 10), r)
            self.assertEqual(overhead_context(d, [(11, "expand", 1)])[0]["tolerance"],
                             [11] if accept else [])

    def test_unobserved_earlier_minute_excluded_from_history_comparison(self):
        d = day_with([920]+[0, 380]*4+[500, 630])
        d.times[1:] += 1
        result, rows = overhead_context(d, [(11, "expand", 1)])
        self.assertEqual(result["fringe"], [11])
        self.assertEqual(rows[d.q.stamps[11]]["kind"], "gap")
        self.assertFalse(result["fresh"] or result["revisit"] or result["tolerance"])

    def test_pair_by_signal_price_before_pnl_and_on_different_dates(self):
        events, logs = {}, []
        for date, t, px in (("2025-01-01", "01", 99), ("2025-01-01", "02", 99),
                            ("2025-02-03", "01", 101), ("2025-02-05", "01", 102)):
            k = date+"T"+t
            e = events.setdefault(date, dict(plans={"fringe": {"added": []}}, events={}))
            e["events"][k] = dict(close=px)
            e["plans"]["fringe"]["added"].append(k)
            logs.append(dict(entry=k, ounces=20, pnl=px))
        pair = price_pair(events, logs)
        self.assertEqual([row["close"] for row in pair], [101, 102])
        logs[3]["pnl"] = -100_000
        self.assertEqual([row["close"] for row in price_pair(events, logs)], [101, 102])
