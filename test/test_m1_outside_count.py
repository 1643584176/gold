import unittest

import numpy as np

from strategies import m1_equal_count as equal
from strategies import m1_outside_count as full
from strategies.m1_market import prefix
from strategies.m1_outside_count_review import crossing, durations
from strategies.m1_outside_profile import observe
from strategies.m1_outside_profile_review import matched
from strategies.m1_prior_excursion import band
from test_m1_intraday_wave import day_with


def sample(old, outside, back=0):
    day = day_with([*old, *outside, back, 999], n=len(old)+len(outside)+3)
    i, k = len(old), len(old)+len(outside)+1
    original = band(day.q.close[:i], 5)
    view = observe(day, i, k, 1, original)
    return day, original, view


class OutsideCountTest(unittest.TestCase):
    def test_old_history_starts_after_last_quote_gap(self):
        day, _, row = sample([0, 0, 0, 0], [12, 13, 14])
        day.times[2:] += 4
        original = band(day.q.close[2:4], 5)
        r = full.count_at(day, row, original)
        self.assertEqual((r["history"], r["before"], r["state"]), (2, 2, "more"))
        self.assertIsNone(full.count_at(day, row, dict(original, count=4)))

    def test_first_return_and_pending_open_are_excluded(self):
        day, old, row = sample([0, 1, 2], [10, 11, 12])
        r = full.count_at(day, row, old)
        self.assertEqual(r["state"], "equal")
        self.assertEqual(r, full.count_at(prefix(day, row["k"]), row, old))
        day.q.close[row["k"]:] = 320011
        self.assertEqual(full.count_at(day, row, old), r)

    def test_shorten_before_break_to_latest_observations(self):
        day, old, row = sample([0, 1, 2, 3, 4], [10, 11, 12])
        regular = full.count_at(day, row, old)
        balanced = equal.balance(day, regular)
        self.assertEqual((regular["state"], balanced["state"]), ("less", "equal"))
        self.assertEqual(balanced["size"], 3)
        self.assertEqual(balanced["prior"], band(day.q.close[2:5], 5))
        self.assertEqual(balanced["unbalanced"], "less")
        self.assertEqual(balanced["outside"], regular["new"])

    def test_shorten_outside_to_last_closes_before_return(self):
        day, old, row = sample([0, 1, 2], [11, 12, 13, 14, 30])
        regular = full.count_at(day, row, old)
        balanced = equal.balance(day, regular)
        self.assertEqual((regular["state"], balanced["state"]), ("more", "less"))
        self.assertEqual(balanced["outside"]["count"], 2)
        self.assertEqual(balanced, equal.balance(prefix(day, row["k"]), regular))

    def test_equal_length_tied_disjoint_winners_are_retained(self):
        day, old, row = sample([0, 1], [11, 12, 30])
        balanced = equal.balance(day, full.count_at(day, row, old))
        self.assertEqual(balanced["state"], "unresolved")
        self.assertTrue(all(balanced["k"] in path for path in equal.signals({"a": balanced}).values()))

    def test_filter_has_no_effect_on_other_states_or_sides(self):
        labels = ("more", "less", "equal", "opposite", "unclear", "single", "direct")
        rows = {i: dict(k=i, side=-1, state=g, width=5) for i, g in enumerate(labels, 1)}
        paths = full.signals(rows)
        self.assertEqual(set(paths["skip_more_apart"]), set(rows)-{1})
        self.assertEqual(set(paths["skip_less_apart"]), set(rows)-{2})
        self.assertEqual(paths["weave_apart"][1], (-1, 5))

    def test_maximum_count_excludes_unused_part_of_the_envelope(self):
        prices = np.array([0, 2, 5])
        b = band(prices, 5)
        self.assertEqual(b["count"], 2)
        self.assertEqual(sum((prices >= b["lower"]) & (prices < b["upper"])), 3)

    def test_age_duration_and_year_match_separately(self):
        r = dict(state="more", history=7, duration=3, side=1, excess=1, depth=1, width=6, span=7)
        rows = {"2025a": r, "2025b": dict(r, state="less", history=6),
                "2025c": dict(r, state="less", history=8), "2026d": dict(r, state="less")}
        outcomes = dict.fromkeys(rows, "follow")
        coarse = matched(rows, outcomes, labels=full.GROUPS)
        self.assertEqual(coarse["all"]["counts"], {"less": 1, "more": 1})
        self.assertEqual(matched(rows, outcomes, labels=full.GROUPS, exact=True), {})

    def test_possible_tie_is_not_counted_as_impossible_to_reach(self):
        result = durations([dict(history=6, duration=i, before=3) for i in (2, 3, 4)])
        self.assertEqual((result["cannot_reach"], result["cannot_exceed"]), (1, 2))

    def test_crossing_requires_positive_net_and_time_to_exit(self):
        day = day_with([0, 30, 40, 32, 19, 15], n=7)
        row = dict(k=1, new=dict(lower=320020, upper=320030))
        order = dict(side=1, price=320000, exit=day.q.stamps[6], pnl=-100)
        result = crossing(day, row, order)
        self.assertEqual(result["reached"], day.q.stamps[2])
        self.assertEqual(result["lost"], day.q.stamps[4])
        self.assertEqual(result["back"], result["lost"])
        order["exit"] = day.q.stamps[5]
        self.assertIsNone(crossing(day, row, order)["back"])

    def test_short_crossing_uses_ask_and_stops_at_quote_gap(self):
        day = day_with([0, -50, -55, -50, -30], n=7)
        row = dict(k=1, new=dict(lower=319970, upper=319980))
        order = dict(side=-1, price=320000, exit=day.q.stamps[6], pnl=120)
        day.times[5:] += 1
        result = crossing(day, row, order)
        self.assertEqual(result["reached"], day.q.stamps[2])
        self.assertEqual(result["back"], day.q.stamps[3])
        self.assertIsNone(result["lost"])


if __name__ == "__main__":
    unittest.main()
