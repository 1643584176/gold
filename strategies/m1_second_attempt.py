"""Replay second tests and independent directional expansions on XAUUSD M1."""

import csv
from collections import deque
from datetime import datetime
from typing import NamedTuple

from .m1_compression import Channel
from .m1_ftmo_breakout import RECENT
from .m1_ftmo_breaks import CALENDAR, MINUTE
from .m1_ftmo_sequence import START, Sequence, write
from .m1_reclaim import ROOT


class Setup(NamedTuple):
    direction: int
    level: float
    peak: float
    pullback: float


class SecondTest:
    def __init__(self, size=30):
        self.trail = Channel(size)
        self.n = 0
        self.upper = self.lower = self.watch = None

    def update(self, high, low, close):
        signal = None
        if self.n >= self.trail.size:
            up, down = high > self.upper, low < self.lower
            if up and down:
                self.watch = None
            elif self.watch:
                d, level, peak, pullback = self.watch
                reach, back = (high, low) if d > 0 else (low, high)
                # A new extreme at the opposite end invalidates the original setup.
                opposite = down if d > 0 else up
                if opposite:
                    self.watch = None
                elif d * (reach - level) >= 0 and d * (close - level) < 0:
                    stop = max(peak, reach) if d > 0 else min(peak, reach)
                    signal = ("fade", -d, stop)
                    self.watch = None
                elif d * (close - peak) > 0:
                    signal = ("push", d, pullback)
                    self.watch = None
                else:
                    pullback = min(pullback, back) if d > 0 else max(pullback, back)
                    peak = max(peak, reach) if d > 0 else min(peak, reach)
                    self.watch = Setup(d, level, peak, pullback)
            if not self.watch and not signal and up != down:
                if up and close < self.upper:
                    self.watch = Setup(1, self.upper, high, low)
                elif down and close > self.lower:
                    self.watch = Setup(-1, self.lower, low, high)
        self.upper = high if not self.n else max(self.upper, high)
        self.lower = low if not self.n else min(self.lower, low)
        self.trail.add(self.n, high, low)
        self.n += 1
        return signal, self.trail.bounds()


class Expansion:
    """Compare five completed minutes to the non-overlapping range preceding them."""
    def __init__(self):
        self.levels = Channel(30)
        self.recent = deque()
        self.n = self.previous = 0
        self.top = self.bottom = None

    def update(self, high, low, close, spread):
        if len(self.recent) == 5:
            h, l, self.base = self.recent.popleft()
            self.levels.add(self.n, h, l)
            self.n += 1
        self.recent.append((high, low, close))
        side = 0
        result = {}
        if self.n >= self.levels.size:
            upper, lower = self.levels.bounds()
            move = close - self.base
            if abs(move) >= max(upper - lower, 20 * (spread + 0.10)):
                side = 1 if close > upper else -1 if close < lower else 0
                if side and side != self.previous:
                    peak = max(q[0] for q in self.recent)
                    trough = min(q[1] for q in self.recent)
                    if abs(move) >= 0.75 * (peak - trough):
                        stop = trough if side > 0 else peak
                        result["drive"] = ("drive", side, stop)
                        if close > self.top or close < self.bottom:
                            result["new_extreme"] = ("new_extreme", side, stop)
                            result["bar_stop"] = ("bar_stop", side, low if side > 0 else high)
                            level = self.top if side > 0 else self.bottom
                            result["lost_level"] = ("lost_level", side, stop, level)
        self.previous = side
        self.top = high if self.top is None else max(self.top, high)
        self.bottom = low if self.bottom is None else min(self.bottom, low)
        return result


class Replay(Sequence):
    def __init__(self, label, stress, start):
        super().__init__("breakout", stress, start)
        self.label, self.ounces = label, 20
        self.exit_next = False

    def process(self, quote, signal, bounds, force):
        a = self.accounts[-1] if self.accounts else None
        if a and a.status.startswith("failed"):
            return
        b = a.book if a else None
        if not signal and a and not (b.side or b.pending or a.status == "target_reached"):
            return
        stamp, op, _, _, _, spread, closing_spread = quote
        if b and b.pending:
            _, side, stop = b.pending
            if (op <= stop if side > 0 else op + spread >= stop):
                b.pending = None
        # The quote is processed first. Only the close can schedule a new order.
        self.step((*quote, None, False, None, 0, bounds, 0), force_exit=force or self.exit_next)
        self.exit_next = False
        a = self.accounts[-1]
        if self.label == "lost_level" and a.book.side and a.status == "pending":
            self.exit_next = a.book.side * (quote[4] - self.level) <= 0
        if force or not signal or a.status != "pending" or a.book.side or stamp[11:16] >= "15:44":
            return
        source, side, stop = signal[:3]
        if source == "lost_level":
            self.level = signal[3]
        stop += closing_spread if side < 0 else 0
        a.source = source
        a.signal(stamp, quote[4], closing_spread, (side, stop), side > 0, stop if side < 0 else None)


def simulate(rows, starts=(START, RECENT)):
    groups = {start: [Replay(label, stress, start) for stress in (False, True)
                      for label in ("fade", "push", "both", "drive", "new_extreme",
                                    "bar_stop", "lost_level")] for start in starts}
    paths = []
    previous, spread, day = None, 0.20, ""
    last = ""
    for stamp, op, high, low, close, _, raw_spread, *_ in rows:
        if stamp[:10] < min(starts):
            continue
        if stamp <= last:
            print("Non-increasing timestamp", stamp)
            return {}
        last = stamp
        if stamp[11:16] > "15:45":
            continue
        now = datetime.fromisoformat(stamp)
        if day != stamp[:10]:
            day = stamp[:10]
            paths = [p for start, group in groups.items() if day >= start for p in group]
        if previous is None or now - previous != MINUTE:
            detector, expansion = SecondTest(), Expansion()
        previous = now
        high, low, close = float(high), float(low), float(close)
        new_spread = max(0.20, int(raw_spread) / 100)
        quote = (stamp, float(op), high, low, close, spread, new_spread)
        spread = new_spread
        force = stamp[11:16] >= "15:45" or CALENDAR.phase(stamp) != "open"
        if force:
            detector, expansion = SecondTest(), Expansion()
            signals, bounds = {}, (high, low)
        else:
            signal, bounds = detector.update(high, low, close)
            signals = expansion.update(high, low, close, new_spread)
            if signal:
                signals[signal[0]] = signals["both"] = signal
        for path in paths:
            path.process(quote, signals.get(path.label), bounds, force)
    for group in groups.values():
        for path in group:
            if path.accounts and path.accounts[-1].status == "pending":
                path.accounts[-1].end = last
    return groups


def main():
    folder = ROOT / "reports"
    folder.mkdir(parents=True, exist_ok=True)
    with (ROOT / "market" / "XAUUSD_M1_2016_2026.csv").open(encoding="utf-8") as f:
        reader = csv.reader(f)
        next(reader)
        groups = simulate(reader)
    for start, paths in groups.items():
        write([p for p in paths if p.accounts], folder, "m1_second_attempt_" + start, include_lots=True)


if __name__ == "__main__":
    main()
