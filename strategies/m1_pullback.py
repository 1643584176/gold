"""M1 trend pullback entry experiments. Run python -m strategies.m1_pullback."""

import csv
from collections import deque
from datetime import datetime, timedelta
from statistics import median
from typing import NamedTuple

from .m1_risk_study import PlannedBook, ROOT, rows


class Signal(NamedTuple):
    side: int
    stop: float
    quiet: bool
    confirmed: bool
    started: str
    reclaimed: str


class Pullback:
    def __init__(self):
        self.phase = "idle"
        self.side = 0
        self.previous = None

    def update(self, now, high, low, close, ticks, fast, slow, width, activity):
        signal = None
        trend = 1 if fast > slow else -1 if fast < slow else 0
        if (self.previous is None or now - self.previous != timedelta(minutes=1)
                or trend != self.side or trend * (close - slow) <= 0):
            self.phase = "idle"
        self.previous = now
        distance = trend * (close - fast)
        if self.phase == "idle":
            if trend and width > 0 and distance >= 3 * width:
                self.side = trend
                self.phase = "extended"
        elif self.phase == "extended":
            if distance <= 0:
                self.phase = "pullback"
                self.started = now.isoformat()
                self.reference = activity
                self.count, self.volume = 1, ticks
                self.extreme = low if trend == 1 else high
        elif self.phase == "pullback":
            self.extreme = min(low, self.extreme) if trend == 1 else max(high, self.extreme)
            if distance > 0:
                self.phase = "reclaimed"
                self.signal = Signal(trend, self.extreme - trend * width,
                                     self.volume < self.count * self.reference, False,
                                     self.started, now.isoformat())
                signal = self.signal
            else:
                self.count += 1
                self.volume += ticks
        elif self.phase == "reclaimed":
            if distance <= 0 or (low <= self.signal.stop if trend == 1 else high >= self.signal.stop):
                self.phase = "idle"
            elif close > self.prev_high if trend == 1 else close < self.prev_low:
                signal = self.signal._replace(confirmed=True)
                self.phase = "idle"
        self.prev_high, self.prev_low = high, low
        return signal


class PullbackBook(PlannedBook):
    def __init__(self, confirmed, quiet, free):
        super().__init__(0.5)
        self.confirmed, self.quiet, self.free = confirmed, quiet, free
        self.leave = None
        self.signals = {}
        self.exits = []
        if free:
            self.slip = 0.0

    def on_open(self, stamp, op, spread):
        if self.leave:
            self.finish(stamp, op - self.slip if self.side == 1 else op + spread + self.slip)
        else:
            super().on_open(stamp, op, spread)

    def finish(self, stamp, fill):
        self.exits.append(self.leave or "")
        self.leave = None
        super().finish(stamp, fill)

    def at_close(self, stamp, close, spread, slow, signal):
        if self.side:
            if self.side * (close - slow) <= 0:
                self.leave = stamp
            self.plan(stamp, close, spread, None, False)
        elif signal and signal.confirmed == self.confirmed and (not self.quiet or signal.quiet):
            stop = signal.stop + (spread if signal.side == -1 else 0)
            self.plan(stamp, close, spread, (signal.side, stop), True)
            if self.pending:
                self.signals[stamp] = signal


def simulate(bars):
    books = {(mode, free): PullbackBook(confirm, quiet, free)
             for mode, confirm, quiet in (("direct", False, False), ("direct_quiet", False, True),
                                          ("confirm", True, False), ("confirm_quiet", True, True))
             for free in (False, True)}
    detector = Pullback()
    history = deque()
    movement = volumes = 0
    fast = slow = None
    spread, previous = 0.20, ""
    for stamp, op, high, low, close, ticks, raw_spread, _ in bars:
        if stamp <= previous:
            print("Non-increasing time", stamp)
            return None
        previous = stamp
        op = float(op)
        for book in books.values():
            if book.pending or book.leave:
                book.on_open(stamp, op, 0 if book.free else spread)
        high, low = float(high), float(low)
        for book in books.values():
            if book.side:
                book.check_stop(stamp, op, high, low, 0 if book.free else spread)
        close, ticks = float(close), int(ticks)
        spread = max(0.20, float(raw_spread) * 0.01)
        fast = close if fast is None else fast + (close - fast) * 2 / 61
        slow = close if slow is None else slow + (close - slow) * 2 / 241
        if len(history) == 60:
            signal = detector.update(datetime.fromisoformat(stamp), high, low, close, ticks,
                                     fast, slow, movement / 60, volumes / 60)
            if stamp >= "2011":
                for book in books.values():
                    if book.side or signal:
                        book.at_close(stamp, close, 0 if book.free else spread, slow, signal)
            old_range, old_ticks = history.popleft()
            movement -= old_range
            volumes -= old_ticks
        history.append((high - low, ticks))
        movement += high - low
        volumes += ticks
    if previous >= "2011" and len(history) == 60:
        return books
    print("Insufficient history")


def main():
    books = simulate(rows())
    if not books:
        return
    folder = ROOT / "reports"
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / "m1_pullback_summary.csv").open("w", encoding="utf-8", newline="") as summary, (
        folder / "m1_pullback_trades.csv"
    ).open("w", encoding="utf-8", newline="") as ledger:
        stats, detail = csv.writer(summary), csv.writer(ledger)
        stats.writerow(("mode", "zero_cost", "exit_year", "count", "median_min", "win_pct",
                        "long_R", "short_R", "net_R", "mean_R", "open_side"))
        detail.writerow(("mode", "zero_cost", "pullback_utc", "reclaim_utc", "signal_utc", "quiet",
                         "side", "entry_utc", "entry", "stop", "exit_signal_utc", "exit_utc",
                         "exit", "minutes", "net_R"))
        for (mode, free), book in books.items():
            records = []
            for t, r, exit_signal in zip(book.trades, book.results, book.exits, strict=True):
                signal = book.signals[t.signal_utc]
                duration = datetime.fromisoformat(t.exit_utc) - datetime.fromisoformat(t.entry_utc)
                mins = int(duration.total_seconds() / 60)
                records.append((t.exit_utc[:4], t.side, mins, r[2]))
                detail.writerow((mode, free, signal.started, signal.reclaimed, t.signal_utc, signal.quiet,
                                 t.side, t.entry_utc, t.entry, t.initial_stop, exit_signal, t.exit_utc,
                                 t.exit, mins, r[2]))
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
