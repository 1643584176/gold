"""M1 impulse, pullback and continuation. Run python -m strategies.m1_continuation."""

import csv
from collections import deque
from typing import NamedTuple

from .m1_directional import Swing
from .m1_risk_study import PlannedBook, ROOT, rows


class Point(NamedTuple):
    index: int
    stamp: str
    price: float
    path: float
    ticks: int


class Setup(NamedTuple):
    side: int
    stop: float
    confirmed: str
    a: Point
    b: Point
    c: Point

    def filters(self):
        a, b, c = self.a, self.b, self.c
        impulse = abs(b.price - a.price)
        retrace = abs(c.price - b.price)
        n1, n2 = b.index - a.index, c.index - b.index
        return {
            "shallow": retrace <= impulse * 0.5,
            "slow": retrace / n2 < impulse / n1,
            "quiet": (c.ticks - b.ticks) / n2 < (b.ticks - a.ticks) / n1,
            "efficient": impulse / (b.path - a.path) > retrace / (c.path - b.path),
        }


class Detector:
    def __init__(self):
        self.swing = Swing(20)
        self.extreme = self.last = self.watch = None
        self.pivots = deque(maxlen=3)
        self.path = self.ticks = 0

    def update(self, index, stamp, close, ticks, volatility):
        if self.last is not None:
            self.path += abs(close - self.last)
        self.last = close
        self.ticks += ticks
        previous = self.swing.extreme
        event = self.swing.update(close, volatility)
        if event:
            # Only now is the previous extreme known to be a pivot.
            self.pivots.append(self.extreme)
            self.watch = None
            if len(self.pivots) == 3:
                a, b, c = self.pivots
                side, stop = event
                if side * a.price < side * c.price < side * b.price:
                    self.watch = Setup(side, stop, stamp, a, b, c)
        if event or previous != self.swing.extreme:
            self.extreme = Point(index, stamp, close, self.path, self.ticks)
        signal = None
        if self.watch and self.watch.side * (close - self.watch.b.price) > 0:
            signal, self.watch = self.watch, None
        return event, signal


class ContinuationBook(PlannedBook):
    def __init__(self):
        super().__init__(0.5)
        self.cover_on_low = False
        self.setups = {}
        self.open_mtm = 0.0

    def mark_equity(self, unrealized):
        self.open_mtm = self.qty * unrealized
        super().mark_equity(unrealized)

    def at_close(self, stamp, close, spread, event, signal):
        if self.side:
            # Confirmed lows trail longs; confirmed highs trail shorts.
            trail = event if event and event[0] == self.side else None
            if trail and self.side < 0:
                trail = (-1, trail[1] + spread)
            self.plan(stamp, close, spread, trail, False)
        elif signal:
            stop = signal.stop + (spread if signal.side < 0 else 0)
            self.plan(stamp, close, spread, (signal.side, stop), True)
            if self.pending:
                self.setups[stamp] = signal


def simulate(bars):
    books = {mode: ContinuationBook() for mode in
             ("base", "shallow", "slow", "quiet", "efficient", "combined", "combined_short")}
    detector = Detector()
    ranges = deque()
    total, previous, spread = 0.0, "", 0.20
    for i, (stamp, op, high, low, close, volume, raw_spread, _) in enumerate(bars):
        if stamp <= previous:
            print("Non-increasing time", stamp)
            return None
        previous = stamp
        op = float(op)
        for book in books.values():
            if book.pending:
                book.on_open(stamp, op, spread)
        high, low = float(high), float(low)
        for book in books.values():
            if book.side:
                book.check_stop(stamp, op, high, low, spread)
        close, spread = float(close), max(0.20, float(raw_spread) * 0.01)
        volatility = total / 1440 if len(ranges) == 1440 else None
        event, signal = detector.update(i, stamp, close, int(volume), volatility)
        ranges.append((high - low) / close)
        total += ranges[-1]
        if len(ranges) > 1440:
            total -= ranges.popleft()
        if stamp < "2011":
            continue
        if signal:
            allowed = signal.filters()
            allowed["combined"] = all(allowed.values())
            allowed["combined_short"] = allowed["combined"] and signal.side == -1
            allowed["base"] = True
        for mode, book in books.items():
            if book.side or signal:
                book.at_close(stamp, close, spread, event, signal if signal and allowed[mode] else None)
    if previous >= "2011":
        return books
    print("No evaluation data")


def main():
    books = simulate(rows())
    if not books:
        return
    folder = ROOT / "reports"
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / "m1_continuation_summary.csv").open("w", encoding="utf-8", newline="") as summary, (
        folder / "m1_continuation_trades.csv"
    ).open("w", encoding="utf-8", newline="") as ledger:
        stats, detail = csv.writer(summary), csv.writer(ledger)
        stats.writerow(("mode", "exit_year", "trades", "win_pct", "long_R", "short_R", "net_R",
                        "mean_R", "stress_R", "full_m1_dd_R", "open_side", "open_entry_utc", "open_mtm_R"))
        detail.writerow(("mode", "a_utc", "a", "b_utc", "b", "c_utc", "c", "confirmed_utc",
                         "shallow", "slow", "quiet", "efficient", "signal_utc", "signal_close",
                         "side", "entry_utc", "entry", "initial_stop", "final_stop",
                         "exit_utc", "exit", "net_R", "stress_R"))
        for mode, book in books.items():
            records = list(zip(book.trades, book.results, strict=True))
            for t, r in records:
                setup = book.setups[t.signal_utc]
                points = [value for p in (setup.a, setup.b, setup.c) for value in (p.stamp, p.price)]
                detail.writerow((mode, *points, setup.confirmed, *setup.filters().values(),
                                 t.signal_utc, r[0], t.side, t.entry_utc, t.entry, t.initial_stop,
                                 t.final_stop, t.exit_utc, t.exit, r[2], r[3]))
            for year in ["all", *sorted({t.exit_utc[:4] for t in book.trades})]:
                group = [(t.side, r[2], r[3]) for t, r in records if year == "all" or t.exit_utc.startswith(year)]
                n = len(group)
                longs = sum(p for d, p, _ in group if d == "long")
                shorts = sum(p for d, p, _ in group if d == "short")
                win = round(100 * sum(p > 0 for _, p, _ in group) / n, 2) if n else ""
                net = longs + shorts
                line = [mode, year, n, win, round(longs, 3), round(shorts, 3), round(net, 3),
                        round(net / n, 5) if n else "", round(sum(s for _, _, s in group), 3)]
                if year == "all":
                    line.extend([round(book.max_dd, 3), book.side, book.opened if book.side else "",
                                 round(book.open_mtm, 4)])
                    print(*line)
                stats.writerow(line + [""] * (13 - len(line)))


if __name__ == "__main__":
    main()
