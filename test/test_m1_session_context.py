import csv
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path
from tempfile import TemporaryDirectory

from strategies.m1_session_context import Context, PHASES, compare_days, relation, session


class SessionTest(unittest.TestCase):
    def test_independent_clock_changes(self):
        for month, day, hour, expected in [
            (1, 5, 7, "asia"), (1, 5, 8, "asia_europe"), (1, 5, 9, "europe"),
            (1, 5, 13, "europe_us"), (1, 5, 17, "us"), (1, 5, 22, None),
            (7, 6, 7, "asia_europe"), (7, 6, 12, "europe_us"), (7, 6, 16, "us"),
            (3, 16, 7, "asia"), (3, 16, 12, "europe_us"),
        ]:
            self.assertEqual(session(datetime(2026, month, day, hour, tzinfo=timezone.utc))[0], expected)

    def test_history_is_prior_only_and_keeps_ties(self):
        ctx = Context()
        start = datetime(2026, 1, 5, 6, tzinfo=timezone.utc)
        for n in range(21):
            result = ctx.update(start + timedelta(weeks=n), 111, 100, 103)
            self.assertEqual(result[3:8], (0, 0, n, 0, n))
        result = ctx.update(start + timedelta(weeks=21), 112, 100, 103)
        self.assertEqual(result[5:8], (20, 20, 0))

    def test_reference_is_frozen_and_resets(self):
        ctx = Context()
        start = datetime(2026, 1, 5, 8, tzinfo=timezone.utc)
        ctx.update(start - timedelta(minutes=1), 110, 100, 105)
        first = ctx.update(start, 120, 105, 109)
        self.assertEqual(first[8:], (110, 100, "back_below_high"))
        for n in range(1, 300):
            result = ctx.update(start + timedelta(minutes=n), 115, 101, 111)
        self.assertEqual(result[8:], (110, 100, "above"))
        overlap = ctx.update(start + timedelta(hours=5), 123, 99, 121)
        self.assertEqual(overlap[8:], (120, 101, "both"))
        self.assertEqual(overlap[3], 30)
        for n in range(301, 541):
            result = ctx.update(start + timedelta(minutes=n), 116, 103, 110)
        self.assertEqual(result[8:], (123, 99, "inside"))
        self.assertEqual(ctx.update(start + timedelta(days=1), 120, 101, 102)[-1], "unknown")

    def test_missing_handoff_and_ambiguous_bar(self):
        ctx = Context()
        start = datetime(2026, 1, 5, 8, tzinfo=timezone.utc)
        ctx.update(start - timedelta(minutes=2), 100, 80, 90)
        result = ctx.update(start, 111, 90, 92)
        self.assertEqual((result[3], result[-1]), (0, "unknown"))
        self.assertEqual(relation(120, 70, 110, (100, 80)), "both")

    def test_daily_comparison_uses_shares_and_excludes_partial_day(self):
        with TemporaryDirectory() as folder:
            path = Path(folder) / "minutes.csv"
            with path.open("w", encoding="utf-8", newline="") as f:
                writer = csv.writer(f)
                writer.writerow(("utc", "session", "range_cents"))
                for phase in PHASES:
                    for i in range(120 if phase == "asia" else 60):
                        writer.writerow(("2026-01-05", phase, 300 if i < 10 else 100))
                writer.writerow(("2026-01-06", "asia", 300))
            compare_days(path)
            with path.with_name("m1_session_days.csv").open(encoding="utf-8") as f:
                rows = list(csv.DictReader(f))
            self.assertEqual(len(rows), 3)
            self.assertEqual(rows[1]["highest_share"], "|".join(PHASES[1:]))
            self.assertEqual(rows[2]["highest_share"], "|".join(PHASES))
