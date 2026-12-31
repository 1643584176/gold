import unittest

import numpy as np

from strategies.m1_intraday_position import compare, matches, point, price_counts, reveal, route, score
from strategies.m1_intraday_precedent import Analogy
from strategies.m1_market import prefix
from test_m1_intraday_wave import day_with


def state(recovery=.7, price=100):
    return dict(kind="step_step", depth="pierced", area="fringe", recovery=recovery, edge=.4,
                relative_width=.15, open_start=False, visit=3, bottom=4, close=price)


class PositionTest(unittest.TestCase):
    def test_same_quote_at_different_stages(self):
        self.assertEqual(route(np.array([90, 110, 120]), 85, 100)["kind"], "first")
        self.assertEqual(route(np.array([130, 110, 120]), 85, 100)["kind"], "no_return")
        self.assertEqual(route(np.array([130, 70, 120]), 85, 100)["kind"], "skipped")
        self.assertEqual(route(np.array([130, 90, 120]), 85, 100)["kind"], "leap_leap")

    def test_interior_closes_exclude_boundary_contacts(self):
        for down in ([], [111]):
            for up in ([], [109]):
                r = route(np.array([150, 120, *down, 100, 95, 90, 100, *up, 120]), 85, 100)
                self.assertEqual((r["down"], r["up"]), (len(down), len(up)))
                self.assertEqual(r["kind"], ("step" if down else "leap")+"_"+("step" if up else "leap"))
                self.assertEqual(r["depth"], "held")
                self.assertEqual(r["recovery"], .5)

    def test_translation_and_scaling_of_frozen_swing(self):
        p = np.array([85, 140, 135, 110, 95, 70, 90, 113, 120])
        a = route(p, 85, 100)
        b = route(7*p+42000, 7*85+42000, 7*100+42000)
        self.assertEqual(a["depth"], "pierced")
        self.assertEqual(a["peak"], 1)
        for key in ("kind", "depth", "edge", "recovery", "touch", "bottom", "back", "reclaim"):
            self.assertEqual(a[key], b[key])

    def test_most_recent_excursion_controls_the_decision(self):
        r = route(np.array([180, 88, 80, 136, 95, 106, 120]), 85, 100)
        self.assertEqual((r["high"], r["low"], r["kind"]), (136, 95, "leap_step"))

    def test_point_needs_no_future_bar_and_gaps_stay_unresolved(self):
        d = day_with([920]+[0, 380]*4+[500, 630, 2000])
        a = point(d, 10)
        self.assertEqual(a, point(prefix(d, 11), 10))
        self.assertEqual(reveal(d, a)[0], "high")
        d.times[11:] += 1
        self.assertEqual(reveal(d, a)[0], "gap")
        d.times[2:] += 1
        self.assertEqual(point(d, 10)["kind"], "gap")


class MatchTest(unittest.TestCase):
    def test_exact_quote_audit_excludes_same_day_without_restricting_matches(self):
        rows = {"2025-01-01T01": state(), "2025-01-01T03": state(), "2026-02-03T01": state(),
                "2026-04-01T03": state(price=500)}
        self.assertEqual(price_counts(rows), dict(events=4, different_date=5, same_close=2))
        self.assertEqual(len(matches(rows)), 2)

    def test_stage_precedes_price_and_matches_are_not_reused(self):
        data = {"2025-01-20": state(.5, 300), "2025-01-21": state(.8, 100),
                "2026-02-15": state(.81, 300), "2026-02-16": state(.8, 100)}
        paired = matches(data)
        self.assertEqual(paired[0]["older"], "2025-01-21")
        self.assertEqual(len({p["older"] for p in paired}), 2)
        self.assertEqual(matches(dict(list(data.items())[:2])), [])

    def test_strict_match_requires_same_approach_to_zone(self):
        a = state()
        self.assertIsNone(score(a, dict(a, area="extended")))
        self.assertIsNone(score(a, dict(a, open_start=True), strict=True))
        self.assertIsNone(score(a, dict(a, visit=5), strict=True))
        self.assertEqual(score(a, dict(a, close=99999)), 0)

    def test_choose_before_reading_outcome_and_dont_substitute(self):
        strategy = Analogy()
        strategy.pool = {"2025-01-01": (state(.4), "high"), "2025-01-02": (state(.7), "cutoff")}
        self.assertFalse(strategy.choose("2025-12-31", state()))
        self.assertFalse(strategy.choose("2026-01-02", state()))
        self.assertEqual(len(strategy.pool), 1)
        self.assertEqual(strategy.choose("2026-01-03", state(.4)),
                         dict(available=True, historical=True, near=False))

    def test_comparison_never_fills_in_unresolved_labels(self):
        pairs = [dict(older="a", newer="b"), dict(older="c", newer="d")]
        labels = {"a": ["low"], "b": ["high"], "c": ["high"], "d": ["gap"]}
        result = compare(pairs, {"b": state()}, labels)
        self.assertEqual((result["resolved"], result["only_near"], result["unresolved"]), (1, 1, 1))
