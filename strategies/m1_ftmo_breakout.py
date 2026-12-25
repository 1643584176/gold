"""Paired 90-day M1 accounts. Run python -B -m strategies.m1_ftmo_breakout."""

import csv
from collections import deque
from datetime import datetime, timedelta
from itertools import takewhile

from .m1_compression import Channel
from .m1_continuation import Detector
from .m1_ftmo import Challenge, INITIAL, OUNCES
from .m1_ftmo_target import MONTHS, elapsed_minutes
from .m1_reclaim import ROOT, rows


RECENT = "2026-10-24"
STARTS = tuple(s for s in MONTHS if s <= "2026-09-01") + (RECENT,)
RULES = ("hybrid", "breakout", "combined")
EARLIER = tuple(f"{year}-{day}" for year in range(2020, 2024)
                for day in ("01-01", "04-02", "07-02", "10-02"))


class TrendBreak:
    def __init__(self, length=720, trail=180):
        self.entry, self.trail = Channel(length), Channel(trail)
        self.fast = self.slow = None
        self.previous = 0

    def update(self, i, high, low, close):
        if self.fast is None:
            self.fast = self.slow = close
        self.fast += (close - self.fast) * 2 / 1441
        self.slow += (close - self.slow) * 2 / 5761
        signal = 0
        if i >= self.entry.size:
            upper, lower = self.entry.bounds()
            side = 1 if close > upper else -1 if close < lower else 0
            if side != self.previous and side * (self.fast - self.slow) > 0:
                signal = side
            self.previous = side
        self.entry.add(i, high, low)
        self.trail.add(i, high, low)
        return signal, self.trail.bounds()


class StrategyAccount(Challenge):
    def __init__(self, rule, start, stress=False, *, ounces=OUNCES):
        super().__init__("hybrid", start, commission_per_fill=ounces / OUNCES if stress else 0.0,
                         exit_at_target=True, ounces=ounces)
        if stress:
            self.book.slip = 0.10
        self.rule = rule
        self.source = ""
        self.sources = []
        self.sizes = []
        self.blocked = set()

    def settle(self, stamp):
        self.sources.append(self.source)
        self.sizes.append(self.ounces)
        super().settle(stamp)

    def decide(self, stamp, close, spread, pivot, buy, sell, breakout, bounds):
        if self.status != "pending":
            return
        b = self.book
        top, bottom = bounds
        if b.side:
            if self.source == "hybrid":
                if pivot:
                    self.signal(stamp, close, spread, pivot, False, None)
            else:
                if self.rule == "combined" and bool(buy) != bool(sell):
                    self.blocked.add(stamp)
                if b.side > 0:
                    b.stop = max(b.stop, bottom)
                else:
                    b.stop = min(b.stop, top + spread)
            return
        if self.rule != "breakout" and (buy or sell):
            self.source = "hybrid"
            self.signal(stamp, close, spread, pivot, buy, sell)
        elif self.rule != "hybrid" and breakout:
            self.source = "breakout"
            stop = bottom if breakout > 0 else top + spread
            self.signal(stamp, close, spread, (breakout, stop), breakout > 0,
                        stop if breakout < 0 else None)


class Window(StrategyAccount):
    def __init__(self, rule, start, stress=False):
        super().__init__(rule, start, stress)
        self.until = (datetime.fromisoformat(self.begin) + timedelta(days=90)).isoformat()


def market(bars, *, with_ticks=False):
    """First return the current quote inputs, then information usable only at its close."""
    detector, channel = Detector(), TrendBreak()
    prices, ranges = deque(), deque()
    total = movement = 0.0
    previous, spread = "", 0.20
    for i, (stamp, op, high, low, close, ticks, raw_spread, _) in enumerate(bars):
        if stamp <= previous:
            print("Non-increasing timestamp", stamp)
            yield None
            return
        op, high, low, close = float(op), float(high), float(low), float(close)
        new_spread = max(0.20, float(raw_spread) * 0.01)
        pivot, setup = detector.update(i, stamp, close, int(ticks), movement / 1440 if len(ranges) == 1440 else None)
        ranges.append((high - low) / close)
        movement += ranges[-1]
        if len(ranges) > 1440:
            movement -= ranges.popleft()
        prices.append(close)
        total += close
        if len(prices) > 28800:
            total -= prices.popleft()
        buy = (pivot and pivot[0] == 1 and len(prices) == 28800
               and close > total / 28800 and detector.swing.reclaimed(1, close))
        sell = setup.stop + new_spread if setup and setup.side < 0 and all(setup.filters().values()) else None
        breakout, bounds = channel.update(i, high, low, close)
        bar = (stamp, op, high, low, close, spread, new_spread, pivot, buy, sell,
               breakout, bounds, abs(channel.fast - channel.slow))
        yield (bar, int(ticks)) if with_ticks else bar
        previous, spread = stamp, new_spread


def simulate(bars, starts=STARTS, *, stress=False):
    accounts = [Window(rule, start, stress) for start in starts for rule in RULES]
    waiting = sorted(accounts, key=lambda a: a.begin, reverse=True)
    active = []
    previous = ""
    for bar in market(bars):
        if bar is None:
            return None
        stamp, op, high, low, close, spread, new_spread, pivot, buy, sell, breakout, bounds, _ = bar
        while waiting and waiting[-1].begin <= stamp:
            active.append(waiting.pop())
        for a in active:
            if stamp >= a.until:
                a.status, a.end = "window_end", previous
                continue
            if a.book.side or a.book.pending:
                a.quote(stamp, op, high, low, close, spread, close_spread=new_spread)
            if a.book.side or buy or sell or breakout:
                a.decide(stamp, close, new_spread, pivot, buy, sell, breakout, bounds)
        active = [a for a in active if a.status == "pending"]
        previous = stamp
    for a in active:
        a.status, a.end = "partial", previous
    return [a for a in accounts if a.end]


def write(accounts, folder, suffix=""):
    base = {a.start: a for a in accounts if a.rule == "hybrid"}
    with (folder / f"m1_ftmo_breakout{suffix}.csv").open("w", encoding="utf-8", newline="") as file, (
        folder / f"m1_ftmo_breakout{suffix}_trades.csv"
    ).open("w", encoding="utf-8", newline="") as ledger:
        out, fills = csv.writer(file), csv.writer(ledger)
        out.writerow(("start_prague", "rule", "status", "end_utc", "closed", "balance", "equity",
                      "min_equity", "max_daily_loss", "open_side", "breakout_closed", "blocked_closed",
                      "blocked_wins", "blocked_net_usd", "holding_gaps", "risk_skips"))
        fills.writerow(("start_prague", "rule", "source", "signal_utc", "side", "entry_utc", "entry",
                        "initial_stop", "exit_utc", "final_stop", "exit", "minutes", "net_usd", "balance"))
        for a in accounts:
            ref = base[a.start]
            missed = [round(after - before, 2) for t, before, after in
                      zip(ref.book.trades, [INITIAL, *ref.settlements[:-1]], ref.settlements)
                      if t.signal_utc in a.blocked and t.exit_utc <= a.end]
            out.writerow((a.start, a.rule, a.status, a.end, len(a.book.trades), a.balance, a.equity,
                          a.minimum, a.max_daily, a.book.side, a.sources.count("breakout"), len(missed),
                          sum(p > 0 for p in missed), round(sum(missed), 2), a.gaps, a.skipped))
            before = INITIAL
            for source, t, after in zip(a.sources, a.book.trades, a.settlements, strict=True):
                fills.writerow((a.start, a.rule, source, *t[:8], elapsed_minutes(t.entry_utc, t.exit_utc),
                                round(after - before, 2), after))
                before = after


def main(stress=False, earlier=False):
    first = "2019" if stress or earlier else "2023"
    starts = EARLIER + STARTS if stress else EARLIER if earlier else STARTS
    bars = takewhile(lambda bar: bar[0] < "2024-01-10", rows()) if earlier else rows()
    accounts = simulate((bar for bar in bars if bar[0] >= first), starts, stress=stress)
    if accounts:
        folder = ROOT / "reports"
        folder.mkdir(parents=True, exist_ok=True)
        write(accounts, folder, "_stress" if stress else "_earlier" if earlier else "")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--stress", action="store_true", help="Add earlier windows and higher costs")
    group.add_argument("--earlier", action="store_true", help="Earlier windows at normal costs")
    main(**vars(parser.parse_args()))
