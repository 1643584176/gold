import unittest
from collections import deque
from datetime import datetime, timedelta

from strategies.m1_market import session
from strategies.m1_range_memory import paths, phase, predict, probability_scores, profile


class RangeMemoryTest(unittest.TestCase):
    def test_calendar_boundaries(self):
        self.assertEqual([phase(f"2026-01-{d:02d}") for d in (1, 10, 11, 20, 21, 31)],
                         [1, 1, 2, 2, 3, 3])

    def test_previous_scale_uses_only_earlier_days(self):
        history = deque(dict(width=w, gap=False) for w in [800]*10+[1200]*10+[1250])
        r = profile("2026-01-05", history)
        self.assertEqual((r["previous_ref"], r["typical"], r["band"]), (1000, 1200, "large"))
        history[-1]["width"] = 750
        self.assertEqual(profile("2026-01-05", history)["band"], "normal")

    def test_yearly_medians_are_frozen_and_sparse_groups_fall_back(self):
        def sample(date, ratio):
            return dict(date=date, phase=phase(date), band="small", previous=910,
                        typical=1000, ratio=ratio)
        rows = [sample("2019-05-01", 1), sample("2020-01-01", 3),
                sample("2020-12-31", 2), sample("2021-01-15", 8)]
        predict(rows)
        self.assertNotIn("pred", rows[0])
        self.assertEqual(rows[1]["pred"]["calendar"], 1000)
        self.assertEqual(rows[2]["pred"]["calendar"], 1000)
        self.assertEqual(rows[3]["pred"]["calendar"], 2000)

    def test_probability_does_not_update_inside_scored_year(self):
        def row(date, ratio, large):
            return dict(date=date, phase=phase(date), band="normal", ratio=ratio, large=large)
        data = [row("2019-01-01", 1.25, 0), row("2020-01-01", 1, 1),
                row("2020-02-11", 1, 0)]
        self.assertEqual(probability_scores(data), dict(wide=[1]*3, large_day=[0.5]*3))

    def test_large_move_starts_at_next_open_and_excludes_gap(self):
        start = datetime.fromisoformat("2026-12-22T06:00:00+00:00")
        rows = [[(start+timedelta(minutes=i)).isoformat(), p, p, p, p, 1, 20]
                for i, p in enumerate((2000, 2001, 2002, 2006, 2006, 2006))]
        day = session(rows)._replace(cutoff=5)
        self.assertEqual(paths(day, 100), dict(legs=1, large=1))
        day.q.op[2] += 1
        self.assertEqual(paths(day, 100)["large"], 0)
        day.times[3:] += 1
        self.assertEqual(paths(day, 100)["legs"], 0)
