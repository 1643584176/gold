"""Command-line entry point for the Smash Day backtest."""

import argparse
import json

from strategies.smash_day import Config, backtest, load_bars


def main() -> None:
    parser = argparse.ArgumentParser(description="Backtest the Smash Day daily reversal strategy.")
    parser.add_argument("csv", help="OHLC CSV with date,open,high,low,close headers")
    parser.add_argument("--extreme-window", type=int, default=0, help="close-extreme window including signal day; 0 disables")
    parser.add_argument("--trend-window", type=int, default=0, help="preceding high/low window; 0 disables")
    parser.add_argument("--holding-days", type=int, default=7, help="minimum trading bars after entry for a profitable exit")
    parser.add_argument("--stop-points", type=float, help="fixed stop distance in points; requires --point-size")
    parser.add_argument("--point-size", type=float, help="price change per point; requires --stop-points")
    parser.add_argument("--quantity", type=float, default=1.0, help="instrument units per trade")
    parser.add_argument("--slippage", type=float, default=0.0, help="adverse price adjustment per fill")
    parser.add_argument("--commission", type=float, default=0.0, help="fixed commission per fill")
    parser.add_argument("--initial-capital", type=float, default=10000.0, help="starting account equity")
    args = parser.parse_args()
    try:
        config = Config(
            extreme_window=args.extreme_window, trend_window=args.trend_window,
            holding_days=args.holding_days, stop_points=args.stop_points, point_size=args.point_size,
            quantity=args.quantity, slippage=args.slippage, commission=args.commission,
            initial_capital=args.initial_capital,
        )
        result = backtest(load_bars(args.csv), config)
    except (OSError, ValueError) as exc:
        parser.exit(2, f"error: {exc}\n")
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
