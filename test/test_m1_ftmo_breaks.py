import unittest
from datetime import datetime, timedelta, timezone

from strategies.m1_ftmo_breaks import BreakCalendar, CALENDAR


START = datetime(2026, 1, 5, 10, tzinfo=timezone.utc)
M = timedelta(minutes=1)


def bar(i, side=0, price=3000):
    return ((START + i * M).isoformat(), price, price, price, price, 0.2, 0.2,
            None, False, None, side, (3010, 2990), 25)


def calendar(minutes=121, known=-10):
    return BreakCalendar([(START + known * M, START + 20 * M, START + (20 + minutes) * M)])


class BreakTest(unittest.TestCase):
    def test_strict_two_hours_and_announcement_time(self):
        self.assertEqual(calendar(120).phase(bar(5)[0]), "open")
        self.assertEqual(calendar().phase(bar(4)[0]), "open")
        self.assertEqual(calendar().phase(bar(5)[0]), "flatten")
        self.assertEqual(calendar(known=10).phase(bar(9)[0]), "open")
        self.assertEqual(calendar(known=10).phase(bar(10)[0]), "flatten")
        self.assertEqual(calendar().phase(bar(20)[0]), "closed")
        self.assertEqual(calendar().phase(bar(141)[0]), "open")

    def test_weekend_and_summer_and_winter_early_closes(self):
        for stamp in ("2026-10-23T21:59", "2026-06-19T16:45", "2026-11-26T19:15",
                      "2026-12-24T18:30"):
            self.assertEqual(CALENDAR.phase(stamp + ":00+00:00"), "flatten")
        self.assertEqual(CALENDAR.phase("2026-06-19T17:00:00+00:00"), "closed")
        self.assertEqual(CALENDAR.phase("2026-10-24T01:30:00+00:00"), "closed")
        self.assertEqual(CALENDAR.phase("2026-10-26T10:00:00+00:00"), "open")
        self.assertEqual(CALENDAR.phase("2020-11-27T16:15:00+00:00"), "flatten")
        self.assertEqual(CALENDAR.phase("2026-11-27T16:15:00+00:00"), "open")
