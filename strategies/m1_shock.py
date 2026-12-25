"""Price recovery after a 15-bar shock. Run python -m strategies.m1_shock."""

import csv
from collections import deque
from datetime import datetime, timedelta
from statistics import median
from typing import NamedTuple

from .m1_failed_breaks import FadeBook, ROOT, rows


class Shock(NamedTuple):
    stamp: str
    start: float
    end: float


class Detector:
    def __init__(self):
        self.history = deque()
        self.total = 0.0
        self.last_side = 0

    def update(self, stamp, op, high, low, close):
        # Keep the last 14 bars separate from the 240-bar reference sample.
        if len(self.history) >= 15:
            self.total += self.history[-15][2]
        signal = None
        if len(self.history) == 254:
            when, start, _ = self.history[-14]
            move = close / start - 1
            side = 0
            if (abs(move) >= max(0.004, 10 * self.total / 240)
                    and datetime.fromisoformat(stamp) - datetime.fromisoformat(when) == timedelta(minutes=14)):
                side = 1 if move < 0 else -1
            if side and side != self.last_side:
                signal = Shock(stamp, start, close)
            self.last_side = side
            self.total -= self.history.popleft()[2]
        self.history.append((stamp, op, (high - low) / close))
        return signal


class RecoveryBook(FadeBook):
    def __init__(self, wait, zero_cost=False):
        super().__init__(zero_cost)
        self.wait = wait
        self.watch = None

    def observe(self, stamp, high, low, close, spread, shock):
        if self.side:
            self.plan(stamp, close, spread, None, False)
            return
        if self.watch:
            a = self.watch
            change = a.start - a.end
            adverse = low if change > 0 else high
            favorable = high if change > 0 else low
            gap = datetime.fromisoformat(stamp) - self.previous != timedelta(minutes=1)
            if gap or (adverse - a.end) / change <= -0.5 or (favorable - a.end) / change >= 0.75:
                self.watch = None
            elif (close - a.end) / change >= 0.25:
                self.watch = None
                self.schedule(stamp, close, spread, a)
                return
        if not self.watch and shock:
            if self.wait:
                self.watch = shock
            else:
                self.schedule(stamp, close, spread, shock)
        if self.watch:
            self.previous = datetime.fromisoformat(stamp)

    def schedule(self, stamp, close, spread, shock):
        change = shock.start - shock.end
        d = 1 if change > 0 else -1
        self.attempt = shock
        self.target = shock.end + change * 0.75
        stop = shock.end - change * 0.5 + (spread if d < 0 else 0)
        self.plan(stamp, close, spread, (d, stop), True)


def simulate(bars):
    books = {(wait, free): RecoveryBook(wait, free) for wait in (False, True) for free in (False, True)}
    detector, previous, spread = Detector(), "", 0.20
    for stamp, op, high, low, close, _, raw_spread, _ in bars:
        if stamp <= previous:
            print("Non-increasing time", stamp)
            return None
        previous = stamp
        op, high, low = float(op), float(high), float(low)
        for book in books.values():
            if book.pending or book.side:
                book.execute(stamp, op, high, low, 0 if book.zero_cost else spread)
        close, spread = float(close), max(0.20, float(raw_spread) * 0.01)
        shock = detector.update(stamp, op, high, low, close)
        if stamp >= "2011":
            for book in books.values():
                if shock or book.watch or book.side:
                    book.observe(stamp, high, low, close, 0 if book.zero_cost else spread, shock)
    if previous >= "2011" and len(detector.history) == 254:
        return books
    print("Insufficient history")


def main():
    books = simulate(rows())
    if not books:
        return
    folder = ROOT / "reports"
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / "m1_shock_summary.csv").open("w", encoding="utf-8", newline="") as summary, (
        folder / "m1_shock_trades.csv"
    ).open("w", encoding="utf-8", newline="") as ledger:
        stats, detail = csv.writer(summary), csv.writer(ledger)
        stats.writerow(("mode", "zero_cost", "exit_year", "trades", "median_min", "win_pct",
                        "long_R", "short_R", "total_R", "mean_R", "open_side"))
        detail.writerow(("mode", "zero_cost", "shock_utc", "start", "end", "signal_utc", "entry_utc",
                         "side", "entry", "stop", "target", "exit_utc", "exit", "reason", "minutes", "net_R"))
        for (wait, free), book in books.items():
            mode = "confirm" if wait else "direct"
            records = []
            for t, r, (a, target, reason) in zip(book.trades, book.results, book.details, strict=True):
                duration = datetime.fromisoformat(t.exit_utc) - datetime.fromisoformat(t.entry_utc)
                mins = int(duration.total_seconds() / 60)
                records.append((t.exit_utc[:4], t.side, mins, r[2]))
                detail.writerow((mode, free, *a, t.signal_utc, t.entry_utc, t.side, t.entry,
                                 t.initial_stop, target, t.exit_utc, t.exit,
                                 "target" if reason == "midpoint" else reason, mins, r[2]))
            for year in ["all", *sorted({r[0] for r in records})]:
                g = [r for r in records if year == "all" or r[0] == year]
                n = len(g)
                longs = sum(r[3] for r in g if r[1] == "long")
                shorts = sum(r[3] for r in g if r[1] == "short")
                line = [mode, free, year, n, median(r[2] for r in g) if n else "",
                        round(100 * sum(r[3] > 0 for r in g) / n, 2) if n else "",
                        round(longs, 3), round(shorts, 3), round(longs + shorts, 3),
                        round((longs + shorts) / n, 5) if n else "", book.side if year == "all" else ""]
                stats.writerow(line)
                if year == "all":
                    print(*line)


if __name__ == "__main__":
    main()
