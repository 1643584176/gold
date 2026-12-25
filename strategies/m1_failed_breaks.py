"""Frozen-range M1 reversal experiments. Run python -m strategies.m1_failed_breaks."""

import csv
from collections import deque
from dataclasses import dataclass
from datetime import datetime, timedelta

from .m1_compression import Channel, PlannedBook, ROOT, rows


@dataclass
class Attempt:
    origin: str
    side: int  # trade direction, +1 fades a downside break
    upper: float
    lower: float
    extreme: float
    outside: bool = False

    def update(self, high, low, close):
        boundary = self.lower if self.side == 1 else self.upper
        distance = self.side * (close - boundary)
        half = (self.upper - self.lower) / 2
        if abs(distance) >= half or (high > self.upper and low < self.lower):
            return "cancel"
        pierced = low < boundary if self.side == 1 else high > boundary
        self.extreme = min(self.extreme, low) if self.side == 1 else max(self.extreme, high)
        if distance < 0:
            self.outside = True
        elif distance > 0 and (self.outside or pierced):
            return "return" if self.outside else "wick"
        return "wait"


class Detector:
    def __init__(self, size=120):
        self.fast, self.slow = Channel(size), Channel(4 * size)
        self.times, self.ticks = deque(), deque()
        self.total = 0
        self.first = self.repeat = None
        self.previous = None

    def update(self, i, stamp, high, low, close, ticks):
        now = datetime.fromisoformat(stamp)
        if self.previous and now - self.previous != timedelta(minutes=1):
            self.first = self.repeat = None
        self.previous = now
        found = {}
        # A second failure needs a separate bar and the original frozen boundary.
        if self.repeat:
            state = self.repeat.update(high, low, close)
            if state in ("return", "wick"):
                found["double"] = self.repeat
            if state != "wait":
                self.repeat = None
        if len(self.times) == self.slow.size:
            start = self.times.popleft()
            if (not self.first and ticks * 60 > 1.5 * self.total and self.total > 0
                    and now - start == timedelta(minutes=self.slow.size)):
                upper, lower = self.fast.bounds()
                top, bottom = self.slow.bounds()
                if 0 < upper - lower <= 0.30 * (top - bottom) and (high > upper) != (low < lower):
                    side = 1 if low < lower else -1
                    self.first = Attempt(stamp, side, upper, lower, low if side == 1 else high)
        if self.first:
            state = self.first.update(high, low, close)
            if state in ("return", "wick"):
                found[state] = self.first
                a = self.first
                self.repeat = Attempt(a.origin, a.side, a.upper, a.lower, a.extreme)
            if state != "wait":
                self.first = None
        self.fast.add(i, high, low)
        self.slow.add(i, high, low)
        self.times.append(now)
        self.ticks.append(ticks)
        self.total += ticks
        if len(self.ticks) > 60:
            self.total -= self.ticks.popleft()
        return found


class FadeBook(PlannedBook):
    def __init__(self, zero_cost=False):
        super().__init__(0.5)
        self.zero_cost = zero_cost
        self.details = []
        if zero_cost:
            self.slip = 0.0

    def at_close(self, stamp, close, spread, attempt):
        if self.side:
            self.plan(stamp, close, spread, None, False)
        elif attempt:
            d = attempt.side
            self.attempt = attempt
            self.target = (attempt.upper + attempt.lower) / 2
            stop = attempt.extreme - d * 0.1 * (attempt.upper - attempt.lower)
            self.plan(stamp, close, spread, (d, stop + (spread if d == -1 else 0)), True)

    def execute(self, stamp, op, high, low, spread):
        if self.pending:
            # Drop invalid setups if the opening quote has already passed the target or stop.
            _, d, stop = self.pending
            if (d == 1 and (op + spread + self.slip >= self.target or op <= stop)) or (
                    d == -1 and (op - self.slip <= self.target or op + spread >= stop)):
                self.pending = None
            else:
                self.on_open(stamp, op, spread)
        if not self.side:
            return
        # Open precedes both extremes. Otherwise resolve ambiguous dual touches stop-first.
        gap_target = op >= self.target if self.side == 1 else op + spread <= self.target
        if not gap_target:
            self.reason = "stop"
            self.check_stop(stamp, op, high, low, spread)
        if self.side and (high >= self.target if self.side == 1 else low + spread <= self.target):
            self.reason = "midpoint"
            self.finish(stamp, self.target - self.side * self.slip)

    def finish(self, stamp, fill):
        self.details.append((self.attempt, self.target, self.reason))
        super().finish(stamp, fill)


def simulate(bars):
    detector = Detector()
    books = {(mode, free): FadeBook(free) for mode in ("return", "wick", "double") for free in (False, True)}
    previous, spread = "", 0.20
    for i, (stamp, op, high, low, close, ticks, raw_spread, _) in enumerate(bars):
        if stamp <= previous:
            print("Non-increasing timestamp", stamp)
            return None
        previous = stamp
        if stamp < "2011":
            continue
        op, high, low = float(op), float(high), float(low)
        for book in books.values():
            if book.side or book.pending:
                book.execute(stamp, op, high, low, 0.0 if book.zero_cost else spread)
        close, spread = float(close), max(0.20, float(raw_spread) * 0.01)
        found = detector.update(i, stamp, high, low, close, int(ticks))
        for (mode, free), book in books.items():
            if book.side or mode in found:
                book.at_close(stamp, close, 0.0 if free else spread, found.get(mode))
    if len(detector.times) == detector.slow.size:
        return books
    print("Insufficient history")


def main():
    books = simulate(rows())
    if not books:
        return
    folder = ROOT / "reports"
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / "m1_failed_breaks_summary.csv").open("w", encoding="utf-8", newline="") as summary, (
        folder / "m1_failed_breaks_trades.csv"
    ).open("w", encoding="utf-8", newline="") as ledger:
        stats, detail = csv.writer(summary), csv.writer(ledger)
        stats.writerow(("mode", "zero_cost", "exit_year", "trades", "win_pct", "long_R", "short_R",
                        "net_R", "avg_R", "full_m1_dd_R", "open_side"))
        detail.writerow(("mode", "zero_cost", "origin_utc", "upper", "lower", "extreme", "signal_utc",
                         "entry_utc", "side", "entry", "stop", "target", "exit_utc", "exit", "reason", "net_R"))
        for (mode, free), book in books.items():
            records = list(zip(book.trades, book.results, book.details, strict=True))
            for t, r, (a, target, reason) in records:
                detail.writerow((mode, free, a.origin, a.upper, a.lower, a.extreme, t.signal_utc, t.entry_utc,
                                 t.side, t.entry, t.initial_stop, target, t.exit_utc, t.exit, reason, r[2]))
            for year in ["all", *sorted({t.exit_utc[:4] for t in book.trades})]:
                group = [(t.side, r[2]) for t, r, _ in records if year == "all" or t.exit_utc.startswith(year)]
                longs = sum(p for d, p in group if d == "long")
                shorts = sum(p for d, p in group if d == "short")
                n = len(group)
                win = round(100 * sum(p > 0 for _, p in group) / n, 2) if n else ""
                net = longs + shorts
                line = [mode, free, year, n, win, round(longs, 3), round(shorts, 3), round(net, 3),
                        round(net / n, 5) if n else ""]
                if year == "all":
                    line.extend([round(book.max_dd, 3), book.side])
                    print(*line)
                stats.writerow(line + [""] * (11 - len(line)))


if __name__ == "__main__":
    main()
