import unittest
from datetime import datetime, timedelta

from strategies.m1_clock_flip import ClockFlip, votes
from strategies.m1_distribution_shift import MODES
from strategies.m1_execution import order
from strategies.m1_market import prefix, session
from strategies.m1_recover31 import Audit


def sample(date, *, omit=None, start=0):
    opening = datetime.fromisoformat(date+"T04:00:00+00:00")
    day = session([[(opening+timedelta(minutes=i)).isoformat(), 2000, 2001, 1999, 2000, 1, 20]
                   for i in range(start, 150) if i != omit])
    return day._replace(cutoff=len(day.times)-1)


def setup(previous=None, today=None):
    p = ClockFlip()
    prior = previous or sample("2026-12-18")
    p.history.append((prior.date, p.snapshot(prior)))
    day = today or sample("2026-12-21")
    k = int(day.times.searchsorted(360))
    day.q.close[day.times < 300] -= 50
    day.q.close[(day.times >= 300) & (day.times < 360)] += 50
    return p, day, k


class ClockTest(unittest.TestCase):
    def test_match_clock_across_weekend_with_different_row_offsets(self):
        p, day, k = setup(sample("2026-12-18", start=-7))
        actual = p.decision(day, k)
        self.assertEqual(actual, (1, dict(previous="2026-12-18", early_votes=(0, 60),
                                          late_votes=(60, 0))))
        self.assertEqual(actual, p.decision(prefix(day, k), k))
        day.q.close[k:] = 180000
        self.assertEqual(actual, p.decision(day, k))

    def test_no_reference_or_missing_minute_on_either_day(self):
        p, day, k = setup()
        self.assertEqual(ClockFlip().decision(day, k)[0], 0)
        for missing in (0, 59, 60, 119):
            for p, day, k in (setup(sample("2026-12-18", omit=missing)),
                              setup(today=sample("2026-12-21", omit=missing))):
                self.assertEqual(p.decision(day, k)[0], 0)
                base = (order(day, k, 1),)
                self.assertTrue(all(seq is base for seq in p(day, base, {}, MODES).values()))

    def test_cutoff_quote_excluded_from_previous_and_current_day(self):
        p, day, k = setup(sample("2026-12-18")._replace(cutoff=119))
        self.assertEqual(p.decision(day, k)[0], 0)
        p, day, k = setup()
        self.assertEqual(p.decision(day._replace(cutoff=k), k)[0], 0)

    def test_equal_closes_do_not_vote_and_majority_is_strict(self):
        p, day, k = setup()
        day.q.close[:30] = 200000
        self.assertEqual(votes(day.q.close[:60]-200000), (0, (0, 30)))
        self.assertEqual(p.decision(day, k)[0], 0)
        day.q.close[29] -= 1
        self.assertEqual(p.decision(day, k)[0], 1)
        day.q.close[:60] = 200050
        self.assertEqual(p.decision(day, k)[0], 0)

    def test_both_directions_and_verified_account_fill(self):
        for direction in (1, -1):
            p, day, k = setup()
            if direction < 0:
                day.q.close[:k] = day.q.close[:k][::-1].copy()
            for side in (1, -1):
                base = (order(day, k, side),)
                info = {}
                plans = p(day, base, info, MODES)
                changed = "follow" if side != direction else "fade"
                self.assertIs(plans["base"], base)
                self.assertEqual(plans["follow"][0][:2], (k, direction))
                self.assertEqual(plans["fade"][0][:2], (k, -direction))
                self.assertEqual(info["changed"], changed)
                audit = Audit(day.date)
                self.assertTrue(audit.step(day, base, plans[changed], info["entry"]))
                self.assertEqual(audit.fills[day.date]["side"], -side)
