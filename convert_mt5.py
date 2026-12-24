"""Convert an exported MT5 daily Bars file to the backtest CSV format."""

import argparse
import csv
from datetime import datetime
from pathlib import Path

from strategies.smash_day import Bar, _validate_bars


def convert(source: Path, destination: Path) -> int:
    with source.open("rb") as stream:
        prefix = stream.read(2)
    encoding = "utf-16" if prefix in (b"\xff\xfe", b"\xfe\xff") else "utf-8-sig"
    bars = []
    with source.open(encoding=encoding, newline="") as stream:
        header = stream.readline()
        delimiter = max(("\t", ",", ";"), key=header.count)
        stream.seek(0)
        reader = csv.reader(stream, delimiter=delimiter)
        fields = next(reader, [])
        names = [name.strip().strip("<>").strip().lower() for name in fields]
        required = ("date", "open", "high", "low", "close")
        if any(names.count(name) != 1 for name in required):
            raise ValueError("input must contain exactly one date, open, high, low and close column")
        indices = [names.index(name) for name in required]
        for row in reader:
            try:
                values = [row[index].strip() for index in indices]
                date_text = values[0]
                date_format = "%Y.%m.%d" if "." in date_text else "%Y-%m-%d"
                parsed_date = datetime.strptime(date_text, date_format)
                if parsed_date.strftime(date_format) != date_text:
                    raise ValueError("invalid date format")
                bars.append(Bar(parsed_date.date().isoformat(), *(float(value) for value in values[1:])))
            except (IndexError, ValueError) as exc:
                raise ValueError(f"input line {reader.line_num}: invalid date or OHLC") from exc
    if not bars:
        raise ValueError("input has no data bars")
    _validate_bars(bars)

    # Exclusive creation protects the source and any existing output.
    stream = destination.open("x", encoding="utf-8", newline="")
    try:
        with stream:
            writer = csv.writer(stream)
            writer.writerow(("date", "open", "high", "low", "close"))
            for bar in bars:
                writer.writerow((bar.date, bar.open, bar.high, bar.low, bar.close))
    except Exception:
        destination.unlink(missing_ok=True)
        raise
    return len(bars)


def main() -> None:
    parser = argparse.ArgumentParser(description="Convert exported MT5 daily bars to backtest CSV.")
    parser.add_argument("source", type=Path, help="MT5 Bars export file")
    parser.add_argument("destination", type=Path, help="new output CSV (must not already exist)")
    args = parser.parse_args()
    try:
        count = convert(args.source, args.destination)
    except (OSError, UnicodeError, csv.Error, ValueError) as exc:
        parser.exit(2, f"error: {exc}\n")
    print(f"Converted {count} bars to {args.destination}")


if __name__ == "__main__":
    main()

