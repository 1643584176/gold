import unittest

from strategies.m1_accounts import limited
from strategies.m1_baseline import combine
from strategies.m1_market import session
from strategies.m1_platform_clock import decision_day, eligible, regular, shift


def quotes(date, *minutes):
    return session([[f"{date}T{minute}:00+00:00", 1900+i, 1901+i, 1899+i, 1900+i, 1, 20]
                    for i, minute in enumerate(minutes)])


class PlatformClockTest(unittest.TestCase):
    def test_eu_switch_and_original_exit(self):
        self.assertEqual(shift("2024-03-20"), 120)
        self.assertEqual(shift("2024-04-02"), 180)
        self.assertEqual(shift("2024-10-30"), 120)
        day = quotes("2024-04-02", "00:00", "03:00", "18:30", "19:45", "22:30")
        previous = quotes("2024-04-01", "20:59", "22:01")
        hours = decision_day(day, previous, "hours")
        full = decision_day(day, previous, "platform")
        original = decision_day(day, previous, "platform_exit")
        self.assertEqual(hours.q.stamps[0], day.q.stamps[0])
        self.assertEqual(full.q.stamps[0], previous.q.stamps[1])
        self.assertEqual(full.times.tolist(), [61, 180, 360, 1290, 1365])
        self.assertEqual(full.q.stamps[full.cutoff], day.q.stamps[3])
        self.assertEqual(original.q.stamps[original.cutoff], day.q.stamps[2])
        self.assertEqual(limited(full, ((1, 1), (2, -1))), ((2, -1),))

    def test_holiday_precedes_platform_exit_and_friday_uses_wall_clock(self):
        for date, times, expected in (
            ("2026-06-19", ("00:00", "16:45", "17:00"), 1),
            ("2024-04-05", ("00:00", "16:45", "19:45"), 1),
            ("2025-11-27", ("00:00", "19:15", "19:30", "19:45"), 1),
        ):
            day = quotes(date, *times)
            self.assertEqual(decision_day(day, None, "platform_exit").cutoff, expected)
            self.assertEqual(decision_day(day, None, "platform").cutoff, day.cutoff)

    def test_prior_evening_is_context_only(self):
        prior = quotes("2024-04-01", "22:00", "22:01")
        day = quotes("2024-04-02", "00:00", "03:00", "04:30", "19:45")
        view = decision_day(day, prior, "platform")
        early = [prior.q.stamps[1], day.q.stamps[0], 1]
        main = [day.q.stamps[1], day.q.stamps[2], -1]
        plan = eligible(view, {"base": [early, main]})
        self.assertEqual(plan, {"base": [main]})
        self.assertEqual(regular(day.date, plan, 180), [main])
        self.assertIsNone(eligible(view, {"base": [early]}))

    def test_main_before_0600_utc_is_not_an_early_leg(self):
        first = ["2024-04-02T03:12", "2024-04-02T04:01", 1, -10, 5]
        retry = ["2024-04-02T05:00", "2024-04-02T06:00", 1, 17, 20]
        delayed = ["2024-04-02T03:21", first[1], 1, -8, 4, 10]
        other = ["2024-04-02T05:01", retry[1], 1, 16, 21, 12]
        row = dict(base=[first, retry], fast4=[delayed, retry+[12]])
        self.assertEqual(combine(row, [first+[10], other], early=0), [delayed, other])
