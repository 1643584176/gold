"""Independent M1 breakout study. Run python -m strategies.m1_compression."""

import csv
from collections import deque
from datetime import datetime, timedelta

from .m1_risk_study import PlannedBook, ROOT, rows


class Channel:
    def __init__(self, size):
        self.size = size
        self.highs, self.lows = deque(), deque()

    def add(self, i, high, low):
        while self.highs and self.highs[-1][1] <= high:
            self.highs.pop()
        while self.lows and self.lows[-1][1] >= low:
            self.lows.pop()
        self.highs.append((i, high))
        self.lows.append((i, low))
        if self.highs[0][0] <= i - self.size:
            self.highs.popleft()
        if self.lows[0][0] <= i - self.size:
            self.lows.popleft()

    def bounds(self):
        return self.highs[0][1], self.lows[0][1]


class Breakout:
    def __init__(self, size=120):
        self.fast, self.slow = Channel(size), Channel(4 * size)
        self.times, self.volumes = deque(), deque()
        self.total = 0
        self.previous = 0
        self.span = timedelta(minutes=self.slow.size)

    def update(self, i, stamp, high, low, close, volume):
        signal = None
        if len(self.times) == self.slow.size:
            first = self.times.popleft()
            upper, lower = self.fast.bounds()
            side = 1 if close > upper else -1 if close < lower else 0
            if side and side != self.previous and datetime.fromisoformat(stamp) - datetime.fromisoformat(first) == self.span:
                top, bottom = self.slow.bounds()
                if top > bottom and upper > lower:
                    ratio = (upper - lower) / (top - bottom)
                    activity = volume * 60 / self.total if self.total else 0.0
                    signal = (side, upper, lower, ratio, activity)
            self.previous = side
        self.times.append(stamp)
        self.total += volume
        self.volumes.append(volume)
        if len(self.volumes) > 60:
            self.total -= self.volumes.popleft()
        self.fast.add(i, high, low)
        self.slow.add(i, high, low)
        return signal


class ChannelBook(PlannedBook):
    def __init__(self, compression, volume, frictionless=False):
        super().__init__(0.5)
        self.compression = compression
        self.volume = volume
        self.frictionless = frictionless
        if frictionless:
            self.slip = 0.0
        self.signals = {}

    def at_close(self, stamp, close, spread, signal, bounds):
        if self.side:
            # Only tighten the stop after the minute has finished.
            top, bottom = bounds
            stop = bottom if self.side == 1 else top + spread
            self.plan(stamp, close, spread, (self.side, stop), False)
        elif signal:
            direction, upper, lower, ratio, activity = signal
            if (self.compression and ratio > 0.30) or (self.volume and activity <= 1.5):
                return
            stop = lower if direction == 1 else upper + spread
            self.plan(stamp, close, spread, (direction, stop), True)
            if self.pending:
                self.signals[stamp] = signal[1:]


def simulate(bars, size=120):
    books = {"plain": ChannelBook(False, False), "compression": ChannelBook(True, False),
             "volume": ChannelBook(False, True), "both": ChannelBook(True, True),
             "both_zero_cost": ChannelBook(True, True, True)}
    detector = Breakout(size)
    previous, spread = "", 0.20
    for i, (stamp, op, high, low, close, ticks, raw_spread, _) in enumerate(bars):
        if stamp <= previous:
            print("Timestamp out of order", stamp)
            return None
        previous = stamp
        if stamp < "2011":
            continue
        op = float(op)
        for book in books.values():
            if book.pending:
                book.on_open(stamp, op, 0.0 if book.frictionless else spread)
        high, low = float(high), float(low)
        for book in books.values():
            if book.side:
                book.check_stop(stamp, op, high, low, 0.0 if book.frictionless else spread)
        close = float(close)
        spread = max(0.20, float(raw_spread) * 0.01)
        signal = detector.update(i, stamp, high, low, close, int(ticks))
        bounds = detector.fast.bounds()
        for book in books.values():
            if book.side or signal:
                book.at_close(stamp, close, 0.0 if book.frictionless else spread, signal, bounds)
    if previous >= "2011" and len(detector.times) == detector.slow.size:
        return books
    print("Insufficient history")


def main():
    books = simulate(rows())
    if not books:
        return
    folder = ROOT / "reports"
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / "m1_compression_summary.csv").open("w", encoding="utf-8", newline="") as summary, (
        folder / "m1_compression_trades.csv"
    ).open("w", encoding="utf-8", newline="") as ledger:
        stats, detail = csv.writer(summary), csv.writer(ledger)
        stats.writerow(("mode", "exit_year", "trades", "win_pct", "long_R", "short_R", "net_R",
                        "mean_R", "full_m1_dd_R", "open_side"))
        detail.writerow(("mode", "signal_utc", "upper", "lower", "width_ratio", "tick_ratio",
                         "signal_close", "entry_utc", "side", "entry", "initial_stop", "final_stop",
                         "exit_utc", "exit", "net_R"))
        for mode, book in books.items():
            records = list(zip(book.trades, book.results, strict=True))
            for t, r in records:
                detail.writerow((mode, t.signal_utc, *book.signals[t.signal_utc], r[0], t.entry_utc,
                                 t.side, t.entry, t.initial_stop, t.final_stop, t.exit_utc, t.exit, r[2]))
            for year in ["all", *sorted({t.exit_utc[:4] for t in book.trades})]:
                group = [(t.side, r[2]) for t, r in records if year == "all" or t.exit_utc.startswith(year)]
                longs = sum(p for d, p in group if d == "long")
                shorts = sum(p for d, p in group if d == "short")
                net = longs + shorts
                wins = sum(p > 0 for _, p in group)
                line = [mode, year, len(group), round(100 * wins / len(group), 2) if group else "",
                        round(longs, 3), round(shorts, 3), round(net, 3), round(net / len(group), 5) if group else ""]
                if year == "all":
                    line.extend([round(book.max_dd, 3), book.side])
                    print(*line)
                stats.writerow(line + [""] * (10 - len(line)))


if __name__ == "__main__":
    main()
