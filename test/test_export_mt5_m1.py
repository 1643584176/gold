import csv
import json
import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest.mock import patch

from export_mt5_m1 import export


UTC = timezone.utc


def rate(when, opening=10, high=11, low=9, close=10):
    return {"time": int(when.timestamp()), "open": opening, "high": high, "low": low,
            "close": close, "tick_volume": 3, "spread": 2, "real_volume": 0}


class FakeMT5:
    TIMEFRAME_M1 = 1

    def __init__(self, chunks):
        self.chunks = iter(chunks)
        self.calls = []

    def symbol_select(self, symbol, enable):
        return True

    def copy_rates_range(self, symbol, timeframe, start, end):
        self.calls.append((symbol, timeframe, start, end))
        return next(self.chunks)

    def last_error(self):
        return (-4, "no history")


class M1ExportTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.output = Path(self.directory.name) / "market.csv"
        self.start = datetime(2020, 1, 31, tzinfo=UTC)
        self.end = datetime(2020, 2, 2, tzinfo=UTC)

    def test_month_chunks_and_coverage(self):
        first = self.start + timedelta(minutes=1)
        second = datetime(2020, 2, 1, tzinfo=UTC)
        mt5 = FakeMT5([[rate(first)], [rate(second)]])
        result = export(mt5, "XAUUSD", self.start, self.end, self.output)
        self.assertEqual(result["bars"], 2)
        self.assertEqual(result["gaps_over_one_minute"], 1)
        self.assertEqual(mt5.calls[0][3], second - timedelta(seconds=1))
        with self.output.open(encoding="utf-8", newline="") as stream:
            rows = list(csv.DictReader(stream))
        self.assertEqual(rows[1]["time_utc"], second.isoformat())
        report = json.loads(self.output.with_suffix(".csv.coverage.json").read_text(encoding="utf-8"))
        self.assertEqual(report["first_utc"], first.isoformat())
        self.assertEqual(report["last_utc"], second.isoformat())

    @patch("export_mt5_m1.time.sleep")
    def test_failed_interval_is_reported(self, sleep):
        mt5 = FakeMT5([None, None, None, [rate(datetime(2020, 2, 1, tzinfo=UTC))]])
        result = export(mt5, "XAUUSD", self.start, self.end, self.output)
        self.assertEqual(result["failed_intervals"][0]["error_code"], -4)
        self.assertEqual(sleep.call_count, 2)

    def test_invalid_or_duplicate_bars_remove_output(self):
        first = self.start + timedelta(minutes=1)
        for rows in ([rate(first), rate(first)], [rate(first, high=8)]):
            with self.subTest(rows=rows), self.assertRaises(ValueError):
                export(FakeMT5([rows]), "XAUUSD", self.start, self.end, self.output)
            self.assertFalse(self.output.exists())

    def test_refuses_overwrite_and_unfinished_minute(self):
        self.output.write_text("existing", encoding="utf-8")
        with self.assertRaises(FileExistsError):
            export(FakeMT5([]), "XAUUSD", self.start, self.end, self.output)
        self.assertEqual(self.output.read_text(encoding="utf-8"), "existing")
        with self.assertRaises(ValueError):
            export(FakeMT5([]), "XAUUSD", self.start, datetime.now(UTC) + timedelta(minutes=1), self.output)


if __name__ == "__main__":
    unittest.main()
