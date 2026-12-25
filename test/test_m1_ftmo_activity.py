import csv
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path
from tempfile import TemporaryDirectory

from strategies.m1_ftmo_acceleration import frames
from strategies.m1_ftmo_activity import Activity, robust_windows, select, session, simulate


START = datetime(2026, 1, 5, 16, 0, tzinfo=timezone.utc)


def candle(stamp, price=3000, ticks=100, width=1, spread=20):
    return stamp.isoformat(), price, price + width, price - width, price, ticks, spread, 0


def series(direction=1, ticks=400, spread=20):
    bars = [candle(START + timedelta(minutes=i)) for i in range(64)]
    bars.append(candle(START + timedelta(minutes=64), 3000 + 8 * direction, ticks, 0.5, spread))
    t, o, h, l, c, *tail = bars[-1]
    bars[-1] = (t, 3000, h if direction > 0 else 3001, 2999 if direction > 0 else l, c, *tail)
    return bars


def signals(bars):
    detector = Activity()
    return [detector.update(f, b[5]) for f, b in zip(frames(bars, "", after_midnight=True), bars)]


class ActivityTest(unittest.TestCase):
    def test_disjoint_hits_and_march_overlap_use_full_calendar_window(self):
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            with (folder / "sample_starts.csv").open("w", encoding="utf-8", newline="") as file:
                out = csv.writer(file)
                out.writerow(("rule", "days", "start_prague", "status", "terminal_utc", "peak_closed_gain", "end_gain"))
                for start, end in (("02-15", "02-24"), ("02-16", "02-24"),
                                   ("03-18", "03-23"), ("04-01", "04-09")):
                    out.writerow(("trial", 14, "2026-" + start, "target_reached", "2026-" + end, 10010, 10010))
            robust_windows(folder, "sample")
            with (folder / "sample_checks.csv").open(encoding="utf-8") as file:
                full, outside, later = list(csv.DictReader(file))
            self.assertEqual((full["hits"], full["disjoint_hits"]), ("4", "3"))
            self.assertEqual((outside["windows"], later["windows"]), ("2", "1"))

    def test_activity_requires_prior_hour_and_mirrored_close(self):
        for side in (1, -1):
            bars = series(side)
            self.assertEqual(signals(bars), [0] * 64 + [side])
            bars.append(candle(START + timedelta(minutes=65), 3000 + side * 12, 900))
            self.assertEqual(signals(bars)[-1], 0)
        self.assertEqual(signals(series(ticks=349))[-1], 0)
        self.assertEqual(signals(series(spread=50))[-1], 0)

    def test_gap_invalidates_activity(self):
        bars = series()
        bars[-1] = ((START + timedelta(minutes=65)).isoformat(), *bars[-1][1:])
        self.assertFalse(signals(bars)[-1])

    def test_prague_dst_and_two_beijing_sessions(self):
        for month in (1, 7):
            stamps = [START.replace(month=month, hour=h, minute=m) for h, m in
                      ((15, 45), (15, 59), (16, 0), (19, 45))]
            x = list(frames([candle(t) for t in stamps], "", after_midnight=True))
            self.assertEqual([session(f) for f in x], [False, False, True, True])
            self.assertEqual([f[4] - f[2] for f in x], [0, -14, 225, 0])
            self.assertEqual(select("day_plus", x[2], 1), (0, None))
            self.assertEqual(select("late_activity", x[2], 1), (1, "activity"))
            self.assertEqual(select("wide_plus", x[2], 1), (0, None))
            self.assertEqual(select("wide_plus", x[2], 1, True), (1, "activity"))

    def test_wide_uses_only_prior_contiguous_minutes(self):
        bars = [candle(START + timedelta(minutes=i), width=1.2) for i in range(60)]
        bars.extend([candle(START + timedelta(minutes=i), width=0.1) for i in (60, 61, 63)])
        detector = Activity()
        flags = []
        for frame in frames(bars, "", after_midnight=True):
            detector.update(frame, 100)
            flags.append(detector.wide)
        self.assertEqual(flags[-4:], [False, True, False, False])

    def test_activity_enters_on_next_open_and_forces_flat(self):
        bars = series()
        bars.append(candle(START + timedelta(minutes=65), 3010))
        bars.append(candle(START.replace(hour=19, minute=45), 3012))
        result = simulate(bars, added=True, start="2026-01-05")
        for study in result:
            a = study.chain.accounts[0]
            if study.label == "day_plus":
                self.assertFalse(a.book.trades)
                continue
            t = a.book.trades[0]
            self.assertAlmostEqual(t.entry, 3010.25)
            self.assertEqual(t.exit_utc, bars[-1][0])
            self.assertEqual(a.book.side, 0)
            self.assertEqual(a.gaps, 1)

    def test_missed_deadline_forces_exit_at_first_available_quote(self):
        bars = series()
        earlier = [((datetime.fromisoformat(b[0]) - timedelta(hours=2)).isoformat(), *b[1:]) for b in bars]
        earlier += [candle(START.replace(hour=15, minute=5), 3010), candle(START, 3009)]
        study = simulate(earlier, added=True, start="2026-01-05")[0]
        a = study.chain.accounts[0]
        self.assertEqual(a.book.trades[0].exit_utc, START.isoformat())
        self.assertEqual(a.gaps, 1)
