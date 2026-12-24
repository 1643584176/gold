"""Read-only export of closed MT5 M1 bars; no account credentials are used."""

import argparse
import csv
import json
import math
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

UTC = timezone.utc


def next_month(value):
    year, month = (value.year + 1, 1) if value.month == 12 else (value.year, value.month + 1)
    return datetime(year, month, 1, tzinfo=UTC)


def export(mt5, symbol, start, end, output):
    """Export [start, end), where end is no later than the current minute."""
    if start.tzinfo is None or end.tzinfo is None or start >= end:
        raise ValueError("start and end must be timezone-aware and start before end")
    if end > datetime.now(UTC).replace(second=0, microsecond=0):
        raise ValueError("end must not include the current unfinished minute")
    output = Path(output)
    report_path = output.with_suffix(output.suffix + ".coverage.json")
    if output.exists() or report_path.exists():
        raise FileExistsError("output or coverage report already exists")
    output.parent.mkdir(parents=True, exist_ok=True)
    if not mt5.symbol_select(symbol, True):
        raise RuntimeError("could not select requested symbol in MT5")

    report = {"symbol": symbol, "timeframe": "M1", "requested_start_utc": start.isoformat(),
              "requested_end_exclusive_utc": end.isoformat(), "bars": 0, "first_utc": None,
              "last_utc": None, "gaps_over_one_minute": 0, "largest_gap_minutes": 0,
              "empty_intervals": [], "failed_intervals": []}
    previous = None
    stream = output.open("x", newline="", encoding="utf-8")
    try:
        with stream:
            writer = csv.writer(stream, lineterminator="\n")
            writer.writerow(("time_utc", "open", "high", "low", "close", "tick_volume", "spread", "real_volume"))
            cursor = start
            while cursor < end:
                boundary = min(next_month(cursor), end)
                rates = None
                for attempt in range(3):
                    rates = mt5.copy_rates_range(symbol, mt5.TIMEFRAME_M1, cursor, boundary - timedelta(seconds=1))
                    if rates is not None:
                        break
                    if attempt < 2:
                        time.sleep(1)
                interval = {"start_utc": cursor.isoformat(), "end_exclusive_utc": boundary.isoformat()}
                if rates is None:
                    interval["error_code"] = mt5.last_error()[0]
                    report["failed_intervals"].append(interval)
                elif len(rates) == 0:
                    report["empty_intervals"].append(interval)
                else:
                    for row in rates:
                        stamp = int(row["time"])
                        if not cursor.timestamp() <= stamp < boundary.timestamp() or (previous is not None and stamp <= previous):
                            raise ValueError("MT5 returned out-of-range, duplicate or unordered timestamps")
                        opening, high, low, close = (float(row[key]) for key in ("open", "high", "low", "close"))
                        if (not all(math.isfinite(x) for x in (opening, high, low, close)) or
                                low > min(opening, close) or high < max(opening, close) or low > high):
                            raise ValueError("MT5 returned invalid OHLC values")
                        iso_time = datetime.fromtimestamp(stamp, UTC).isoformat()
                        writer.writerow((iso_time, opening, high, low, close, int(row["tick_volume"]),
                                         int(row["spread"]), int(row["real_volume"])))
                        if previous is not None and stamp - previous > 60:
                            report["gaps_over_one_minute"] += 1
                            report["largest_gap_minutes"] = max(report["largest_gap_minutes"], (stamp - previous) / 60)
                        previous = stamp
                        report["first_utc"] = report["first_utc"] or iso_time
                        report["last_utc"] = iso_time
                        report["bars"] += 1
                print(f"{cursor.date()} to {boundary.date()}: {0 if rates is None else len(rates)} bars", flush=True)
                cursor = boundary
        if not report["bars"]:
            raise RuntimeError("no bars were returned")
        with report_path.open("x", encoding="utf-8") as report_stream:
            report_stream.write(json.dumps(report, indent=2))
    except Exception:
        output.unlink(missing_ok=True)
        raise
    return report


def main():
    parser = argparse.ArgumentParser(description="Export closed M1 bars from an existing MT5 session, without trading.")
    parser.add_argument("output", type=Path)
    parser.add_argument("--symbol", default="XAUUSD")
    parser.add_argument("--start", required=True, help="UTC start date YYYY-MM-DD")
    parser.add_argument("--end", help="exclusive UTC end date YYYY-MM-DD; defaults to current closed minute")
    parser.add_argument("--terminal", help="path to existing MT5 terminal executable")
    args = parser.parse_args()
    try:
        import MetaTrader5 as mt5

        start = datetime.strptime(args.start, "%Y-%m-%d").replace(tzinfo=UTC)
        end = (datetime.strptime(args.end, "%Y-%m-%d").replace(tzinfo=UTC) if args.end
               else datetime.now(UTC).replace(second=0, microsecond=0))
        options = {"path": args.terminal, "timeout": 10000} if args.terminal else {"timeout": 10000}
        if not mt5.initialize(**options):
            raise RuntimeError("could not initialize MT5; start and sign into the terminal locally")
        try:
            terminal = mt5.terminal_info()
            if terminal is None or not terminal.connected:
                raise RuntimeError("MT5 is not connected to its server")
            report = export(mt5, args.symbol, start, end, args.output)
        finally:
            mt5.shutdown()
        print(f"Exported {report['bars']} bars; failed intervals: {len(report['failed_intervals'])}; "
              f"empty intervals: {len(report['empty_intervals'])}")
    except (ImportError, OSError, ValueError, RuntimeError) as exc:
        parser.exit(2, f"error: {exc}\n")


if __name__ == "__main__":
    main()
