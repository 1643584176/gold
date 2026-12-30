import unittest
from datetime import datetime, timedelta
from pathlib import Path
from tempfile import TemporaryDirectory

from strategies.m1_clock_audit import check_buckets
from strategies.m1_execution import costlier, net, order
from strategies.m1_market import prefix, session
from strategies.m1_utc_market import OUTPUT, build_index, capped, deadline, utc_day, utc_stamp
from strategies.m1_utc_one_r import locate, path_features, take


class ClockTest(unittest.TestCase):
    def test_european_clock_and_ambiguous_minutes(self):
        for label, utc in (("2024-01-31T21:00", "2024-01-31T19:00"),
                           ("2024-03-20T20:00", "2024-03-20T18:00"),
                           ("2024-09-19T00:30", "2024-09-18T21:30"),
                           ("2024-10-30T20:00", "2024-10-30T18:00")):
            self.assertEqual(utc_stamp(label+":00+00:00"), utc+":00+00:00")
        for stamp in ("2024-03-31T03:45:00+00:00", "2024-10-27T03:15:00+00:00"):
            self.assertIsNone(utc_stamp(stamp))

    def test_spans_files_and_server_midnight_without_filling_holes(self):
        OUTPUT.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=OUTPUT) as temp:
            files = [Path(temp)/f"{i}.csv" for i in range(2)]
            for p, stamps in zip(files, (["2024-09-18T23:59"],
                                         ["2024-09-19T01:00", "2024-09-19T03:00"])):
                p.write_text("time_utc,open,high,low,close,tick_volume,spread\r\n"+"".join(
                    s+":00+00:00,2000,2001,1999,2000,1,20\r\n" for s in stamps), encoding="utf-8")
            index = build_index(files)
            day = utc_day("2024-09-18", index, files)
            self.assertEqual(day.times.tolist(), [1259, 1320])
            self.assertEqual(utc_day("2024-09-19", index, files).times.tolist(), [0])
            self.assertEqual(day.cutoff, 1)
            self.assertEqual(check_buckets(day, 60, [1]*20), [1]*18+[200000]*2)

    def test_priority_of_holiday_and_next_quoted_open(self):
        self.assertEqual(deadline("2025-11-27"), 19*60+15)
        self.assertEqual(deadline("2025-11-29"), 0)
        for date, expected in (("2025-11-27", 1), ("2025-05-27", 3)):
            rows = [[date+"T"+t+":00+00:00", 2000, 2000, 2000, 2000, 1, 20]
                    for t in ("19:14", "19:15", "19:44", "20:00")]
            self.assertEqual(capped(session(rows)).cutoff, expected)


def sample():
    start = datetime.fromisoformat("2024-06-04T06:00:00+00:00")
    day = session([[(start+timedelta(minutes=i)).isoformat(), 2000, 2001, 1999, 2000, 1, 20]
                   for i in (0, 1, 2, 5, 6, 7)])
    return day._replace(cutoff=5)


class OneRTest(unittest.TestCase):
    def test_reprice_close_and_next_available_open(self):
        for side in (1, -1):
            day = sample()
            day.q.close[2] += side*1120
            day.q.op[3] += side*400
            tr = order(day, 1, side)
            self.assertEqual(locate(day, (tr,)), (0, 3, 21200, 0))
            self.assertIsNotNone(path_features(prefix(day, 3), tr, 0, 21200))
            self.assertEqual(net(take(day, (tr,))[0]), 6800)
            self.assertIsNone(locate(day, (costlier(tr, 20),)))
            self.assertEqual(day.times[3]-day.times[2], 3)

    def test_stop_before_touch_and_recovery_of_first_realized_loss(self):
        day = sample()
        day.q.low[1] = 198000
        day.q.close[1] = 201200
        day.q.close[3] = 201120
        day.q.close[4] = 202180
        first, second = order(day, 1, 1), order(day, 3, 1)
        self.assertEqual(net(first), -21200)
        self.assertEqual(locate(day, (first, second)), (1, 5, 21200, -21200))
        self.assertIsNone(locate(day, (first,)))


if __name__ == "__main__":
    unittest.main()
