import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from strategies.smash_day import Bar, Config, _signal, backtest, load_bars


def bar(day, opening, high, low, close):
    return Bar(f"2024-01-{day:02d}", opening, high, low, close)


class SmashDayTests(unittest.TestCase):
    def setUp(self):
        self.bars = [bar(1, 10, 11, 9, 10), bar(2, 10, 10, 7, 8)]

    def test_long_time_exit_and_costs(self):
        bars = self.bars + [bar(3, 10, 12, 9, 11), bar(4, 11, 13, 10, 12)]
        result = backtest(bars, Config(holding_days=1, quantity=2, slippage=0.1, commission=0.5))
        trade = result["trades"][0]
        self.assertEqual(trade["exit_reason"], "profitable_time_exit")
        self.assertAlmostEqual(trade["entry_price"], 10.1)
        self.assertAlmostEqual(trade["exit_price"], 11.9)
        self.assertAlmostEqual(trade["net_pnl"], 2.6)
        self.assertAlmostEqual(result["summary"]["final_equity"], 10002.6)

    def test_short_mirror_and_opposite_exit(self):
        bars = [bar(1, 10, 11, 9, 10), bar(2, 10, 13, 10, 12),
                bar(3, 10, 11, 8, 9), bar(4, 9, 10, 6, 7)]
        result = backtest(bars, Config())
        trade = result["trades"][0]
        self.assertEqual((trade["side"], trade["entry_price"], trade["exit_reason"]),
                         ("short", 10, "opposite_signal"))
        self.assertEqual(trade["exit_price"], 7)
        self.assertIsNone(result["open_position"])

    def test_order_expires_after_one_day(self):
        bars = self.bars + [bar(3, 8, 9, 7, 8), bar(4, 9, 12, 8, 11)]
        result = backtest(bars, Config())
        self.assertEqual(result["trades"], [])
        self.assertIsNone(result["open_position"])

    def test_gap_entry_and_later_gap_stop(self):
        bars = self.bars + [bar(3, 12, 13, 11.5, 12), bar(4, 9, 10, 8, 9)]
        trade = backtest(bars, Config(stop_points=1, point_size=1))["trades"][0]
        self.assertEqual((trade["entry_price"], trade["exit_price"], trade["exit_reason"]), (12, 9, "stop"))

    def test_same_bar_stop_is_conservative(self):
        bars = self.bars + [bar(3, 8, 11, 7, 10)]
        trade = backtest(bars, Config(stop_points=1, point_size=1))["trades"][0]
        self.assertEqual((trade["entry_price"], trade["exit_price"]), (10, 9))

    def test_open_fill_immediate_stop_uses_open_when_slippage_exceeds_stop(self):
        cases = [
            (self.bars + [bar(3, 12, 13, 11, 12)], 14, 10),
            ([bar(1, 10, 11, 9, 10), bar(2, 10, 13, 10, 12),
              bar(3, 7, 8, 6, 7)], 5, 9),
        ]
        for bars, entry, exit_price in cases:
            with self.subTest(entry=entry):
                trade = backtest(bars, Config(stop_points=1, point_size=1, slippage=2))["trades"][0]
                self.assertEqual((trade["entry_price"], trade["exit_price"], trade["exit_reason"]),
                                 (entry, exit_price, "stop"))

    def test_entry_day_opposite_signal_does_not_close_position(self):
        bars = self.bars + [bar(3, 10, 12, 9, 11)]
        result = backtest(bars, Config())
        self.assertEqual(result["trades"], [])
        self.assertEqual(result["open_position"]["side"], "long")

    def test_opposite_signal_closes_then_opposite_order_waits_for_next_day(self):
        bars = self.bars + [bar(3, 10, 12, 9, 10), bar(4, 10, 14, 10, 13),
                            bar(5, 10, 11, 8, 9)]
        result = backtest(bars, Config())
        self.assertEqual(result["trades"][0]["exit_reason"], "opposite_signal")
        self.assertEqual(result["trades"][0]["exit_date"], "2024-01-04")
        self.assertEqual(result["open_position"]["side"], "short")
        self.assertEqual(result["open_position"]["entry_date"], "2024-01-05")

    def test_signal_is_strict_and_short_filters_are_mirrored(self):
        bars = [bar(1, 10, 11, 9, 10), bar(2, 10, 11, 9, 11)]
        self.assertEqual(_signal(bars, 1, Config()), 0)
        bars = [bar(1, 10, 11, 8, 10), bar(2, 10, 11, 9, 10), bar(3, 11, 13, 10, 12)]
        self.assertEqual(_signal(bars, 2, Config(extreme_window=3, trend_window=1)), -1)
        bars[0] = bar(1, 10, 11, 10, 10)
        self.assertEqual(_signal(bars, 2, Config(trend_window=1)), 0)

    def test_filters_require_history_and_accept_ties(self):
        bars = [bar(1, 10, 12, 9, 10), bar(2, 10, 11, 9, 10), bar(3, 9, 10, 7, 8)]
        self.assertEqual(_signal(bars, 2, Config(extreme_window=3, trend_window=1)), 1)
        self.assertEqual(_signal(bars, 2, Config(extreme_window=4)), 0)
        self.assertEqual(_signal(bars, 2, Config(trend_window=2)), 0)
        bars[0] = bar(1, 10, 10, 9, 10)
        self.assertEqual(_signal(bars, 2, Config(trend_window=1)), 0)

    def test_open_position_and_drawdown_are_marked_to_market(self):
        bars = self.bars + [bar(3, 10, 11, 8, 9)]
        result = backtest(bars, Config(commission=1, quantity=2))
        self.assertEqual(result["open_position"]["unrealized_pnl"], -2)
        self.assertEqual(result["summary"]["final_equity"], 9997)
        self.assertEqual(result["summary"]["max_drawdown"], 3)
        self.assertIsNone(result["summary"]["profit_factor"])

    def test_invalid_inputs(self):
        for kwargs in ({"stop_points": 2}, {"point_size": 0, "stop_points": 1},
                       {"quantity": float("nan")}, {"holding_days": -1}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                Config(**kwargs)
        for bars in ([bar(1, 10, 9, 8, 10)], [self.bars[0], self.bars[0]], []):
            with self.subTest(bars=bars), self.assertRaises(ValueError):
                backtest(bars, Config())

    def test_csv_and_cli(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "bars.csv"
            path.write_text("date,open,high,low,close\n2024-01-01,10,11,9,10\n"
                            "2024-01-02,10,10,7,8\n2024-01-03,10,12,9,11\n", encoding="utf-8")
            self.assertEqual(len(load_bars(str(path))), 3)
            entry = Path(__file__).resolve().parents[1] / "main.py"
            completed = subprocess.run([sys.executable, str(entry), str(path)], capture_output=True, text=True, check=True)
            self.assertEqual(json.loads(completed.stdout)["open_position"]["side"], "long")
            path.write_text("date,open\n2024-01-01,1\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                load_bars(str(path))


if __name__ == "__main__":
    unittest.main()
