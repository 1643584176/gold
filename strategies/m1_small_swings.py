"""Small-swing reclaim research. Run python -m strategies.m1_small_swings."""

import csv
from collections import deque
from datetime import datetime
from statistics import mean, median

from .m1_directional import Swing
from .m1_risk_study import PlannedBook, ROOT, rows


class SmallSwingBook(PlannedBook):
    def __init__(self, multiplier):
        super().__init__(0.5)
        self.swing = Swing(multiplier)
        self.cover_on_low = False
        self.exit_signal = None
        self.exit_signals = []

    def on_open(self, stamp, op, spread):
        if self.exit_signal:
            fill = op - self.slip if self.side == 1 else op + spread + self.slip
            self.finish(stamp, fill)
        else:
            super().on_open(stamp, op, spread)

    def finish(self, stamp, fill):
        self.exit_signals.append(self.exit_signal or "")
        self.exit_signal = None
        super().finish(stamp, fill)

    def at_close(self, stamp, close, spread, volatility, trend):
        pivot = self.swing.update(close, volatility)
        if self.side:
            if pivot and pivot[0] == -self.side:
                self.exit_signal = stamp
            self.plan(stamp, close, spread, None, False)
        elif pivot and trend is not None:
            side, stop = pivot
            if side * (close - trend) > 0 and self.swing.reclaimed(side, close):
                self.plan(stamp, close, spread, (side, stop + (spread if side < 0 else 0)), True)


def simulate(bars):
    books = {k: SmallSwingBook(k) for k in (3, 5, 8, 12)}
    prices, ranges = deque(), deque()
    total = movement = 0.0
    previous, spread = "", 0.20
    for stamp, op, high, low, close, _, raw_spread, _ in bars:
        if stamp <= previous:
            print("Non-increasing timestamp", stamp)
            return None
        previous = stamp
        op = float(op)
        for book in books.values():
            if book.pending or book.exit_signal:
                book.on_open(stamp, op, spread)
        high, low = float(high), float(low)
        for book in books.values():
            if book.side:
                book.check_stop(stamp, op, high, low, spread)
        close = float(close)
        spread = max(0.20, float(raw_spread) * 0.01)
        volatility = movement / 240 if len(ranges) == 240 else None
        ranges.append((high - low) / close)
        movement += ranges[-1]
        if len(ranges) > 240:
            movement -= ranges.popleft()
        prices.append(close)
        total += close
        if len(prices) > 1440:
            total -= prices.popleft()
        trend = total / 1440 if stamp >= "2011" and len(prices) == 1440 else None
        for book in books.values():
            book.at_close(stamp, close, spread, volatility, trend)
    if previous >= "2011" and len(prices) == 1440:
        return books
    print("Insufficient history")


def main():
    books = simulate(rows())
    if not books:
        return
    folder = ROOT / "reports"
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / "m1_small_swings_summary.csv").open("w", encoding="utf-8", newline="") as summary, (
        folder / "m1_small_swings_trades.csv"
    ).open("w", encoding="utf-8", newline="") as ledger:
        stats, detail = csv.writer(summary), csv.writer(ledger)
        stats.writerow(("multiplier", "exit_year", "trades", "mean_min", "median_min", "15_to_60_min",
                        "over_60_to_240_min", "over_240_min", "win_pct", "net_R", "stress_R", "open_side"))
        detail.writerow(("multiplier", "side", "signal_utc", "entry_utc", "entry", "stop",
                         "exit_signal_utc", "exit_utc", "exit", "minutes", "net_R", "stress_R"))
        for k, book in books.items():
            records = []
            for t, r, signal in zip(book.trades, book.results, book.exit_signals, strict=True):
                duration = datetime.fromisoformat(t.exit_utc) - datetime.fromisoformat(t.entry_utc)
                minutes = int(duration.total_seconds() / 60)
                records.append((t.exit_utc[:4], minutes, r[2], r[3]))
                detail.writerow((k, t.side, t.signal_utc, t.entry_utc, t.entry, t.initial_stop,
                                 signal, t.exit_utc, t.exit, minutes, r[2], r[3]))
            for year in ["all", *sorted({row[0] for row in records})]:
                group = [row for row in records if year == "all" or row[0] == year]
                durations = [row[1] for row in group]
                n = len(group)
                line = [k, year, n, round(mean(durations), 2) if n else "", median(durations) if n else "",
                        sum(15 <= m <= 60 for m in durations), sum(60 < m <= 240 for m in durations),
                        sum(m > 240 for m in durations), round(100 * sum(r[2] > 0 for r in group) / n, 2) if n else "",
                        round(sum(r[2] for r in group), 3), round(sum(r[3] for r in group), 3),
                        book.side if year == "all" else ""]
                stats.writerow(line)
                if year == "all":
                    print(*line)


if __name__ == "__main__":
    main()
