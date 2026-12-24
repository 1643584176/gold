import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from convert_mt5 import convert
from strategies.smash_day import load_bars


class Mt5ConversionTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.source = Path(self.directory.name) / "mt5.csv"
        self.destination = Path(self.directory.name) / "bars.csv"

    def test_tab_export_bom_and_extra_columns(self):
        self.source.write_text(
            "<DATE>\t<TIME>\t<OPEN>\t<HIGH>\t<LOW>\t<CLOSE>\t<TICKVOL>\n"
            "2024.01.01\t00:00:00\t10\t11\t9\t10\t42\n"
            "2024.01.02\t00:00:00\t10\t10\t7\t8\t55\n",
            encoding="utf-16",
        )
        self.assertEqual(convert(self.source, self.destination), 2)
        bars = load_bars(str(self.destination))
        self.assertEqual((bars[0].date, bars[1].close), ("2024-01-01", 8))

    def test_comma_iso_and_semicolon_dot_dates(self):
        for delimiter, date in ((",", "2024-01-01"), (";", "2024.01.01")):
            with self.subTest(delimiter=delimiter):
                self.source.write_text(delimiter.join(("date", "open", "high", "low", "close")) + "\n" +
                                       delimiter.join((date, "10", "11", "9", "10")) + "\n", encoding="utf-8-sig")
                self.assertEqual(convert(self.source, self.destination), 1)
                self.assertEqual(load_bars(str(self.destination))[0].date, "2024-01-01")
                self.destination.unlink()

    def test_invalid_input_never_creates_output(self):
        cases = (
            "date,open\n2024-01-01,10\n",
            "date,open,high,low,close\n",
            "date,open,high,low,close\n2024-1-01,10,11,9,10\n",
            "date,open,high,low,close\n2024-01-01,10,8,9,10\n",
            "date,open,high,low,close\n2024-01-01,10,11,9,10\n2024-01-01,10,11,9,10\n",
            "date,open,high,low,close\n2024-01-02,10,11,9,10\n2024-01-01,10,11,9,10\n",
        )
        for content in cases:
            with self.subTest(content=content):
                self.source.write_text(content, encoding="utf-8")
                with self.assertRaises(ValueError):
                    convert(self.source, self.destination)
                self.assertFalse(self.destination.exists())

    def test_existing_output_is_not_overwritten(self):
        self.source.write_text("date,open,high,low,close\n2024-01-01,10,11,9,10\n", encoding="utf-8")
        self.destination.write_text("keep", encoding="utf-8")
        with self.assertRaises(FileExistsError):
            convert(self.source, self.destination)
        self.assertEqual(self.destination.read_text(encoding="utf-8"), "keep")
        with self.assertRaises(FileExistsError):
            convert(self.source, self.source)

    def test_cli(self):
        self.source.write_text("<DATE>\t<OPEN>\t<HIGH>\t<LOW>\t<CLOSE>\n"
                               "2024.01.01\t10\t11\t9\t10\n", encoding="utf-8")
        script = Path(__file__).resolve().parents[1] / "convert_mt5.py"
        result = subprocess.run([sys.executable, str(script), str(self.source), str(self.destination)],
                                capture_output=True, text=True, check=True)
        self.assertIn("Converted 1 bars", result.stdout)
        self.assertEqual(load_bars(str(self.destination))[0].date, "2024-01-01")


if __name__ == "__main__":
    unittest.main()
