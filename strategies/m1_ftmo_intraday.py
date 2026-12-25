"""Same-day exits on the single-account M1 replay. Run python -B -m strategies.m1_ftmo_intraday."""

import csv
from collections import deque
from datetime import datetime
from itertools import takewhile

from .m1_compression import Channel
from .m1_ftmo import PRAGUE, local_day
from .m1_ftmo_breakout import market
from .m1_ftmo_sequence import START, Sequence, midnight_utc, write
from .m1_reclaim import ROOT, rows


CUTOFF = 18 * 60
RULES = ("filtered", "channel", "expansion", "rejection")


class DailySignals:
    def __init__(self):
        self.day = None
        self.short, self.long = deque(), deque()
        self.recent = self.total = 0.0

    def update(self, day, op, high, low, close):
        if self.day != day:
            self.day = day
            self.count = self.previous = 0
            self.channel, self.trail = Channel(180), Channel(60)
        direction = rejection = 0
        elevated = len(self.long) == 1440 and self.recent * 24 > self.total * 1.25
        if self.count >= 180:
            top, bottom = self.channel.bounds()
            side = 1 if close > top else -1 if close < bottom else 0
            if side != self.previous:
                direction = side
            self.previous = side
            if elevated and bottom < close < top:
                if high > top and low >= bottom and close < op:
                    rejection = -1
                elif low < bottom and high <= top and close > op:
                    rejection = 1
        self.channel.add(self.count, high, low)
        self.trail.add(self.count, high, low)
        self.count += 1
        width = (high - low) / close
        self.short.append(width)
        self.long.append(width)
        self.recent += width
        self.total += width
        if len(self.short) > 60:
            self.recent -= self.short.popleft()
        if len(self.long) > 1440:
            self.total -= self.long.popleft()
        return direction, direction if elevated else 0, rejection, self.trail.bounds()


class Intraday(Sequence):
    def __init__(self, label, stress=False, start=START):
        super().__init__("filtered" if label == "filtered" else "breakout", stress, start)
        self.label = label
        self.deadlines = set()
        self.midpoint_exits = set()
        self.planned_exits = {}

    def process(self, bar, day, minute, ready, cutoff=CUTOFF):
        a = self.accounts[-1] if self.accounts else None
        if a and a.book.pending and local_day(a.book.pending[0]) != day:
            a.book.pending = None
        carry = bool(a and a.book.side and a.day != day)
        force = minute >= cutoff or carry
        if force and a and a.status == "pending" and a.book.side and not a.target_pending:
            self.deadlines.add(bar[0])
        self.step(bar, force_exit=force, allow_entry=ready and minute < cutoff - 1)


def covers_cost(mean_relative_width, close, spread):
    # Freeze the signal definition across both execution-cost scenarios.
    return mean_relative_width * close >= 4 * (spread + 2 * 0.05)


def beijing_cutoff(prague_time):
    # Beijing 23:45 is 15:45 UTC. Prague's UTC offset changes with daylight saving.
    return 15 * 60 + 45 + int(prague_time.utcoffset().total_seconds() / 60)


def simulate(bars, start=START, *, cost_filter=False, beijing=False):
    rules = ("filtered", "expansion") if cost_filter else RULES
    paths = [Intraday(label, stress, start) for stress in (False, True) for label in rules]
    signals = DailySignals()
    last = ""
    for bar in market(bars):
        if bar is None:
            return None
        last, op, high, low, close = bar[:5]
        now = datetime.fromisoformat(last).astimezone(PRAGUE)
        day, minute = now.date().isoformat(), now.hour * 60 + now.minute
        cutoff = beijing_cutoff(now) if beijing else CUTOFF
        liquid = not cost_filter or covers_cost(signals.recent / 60, close, bar[6])
        channel, expansion, rejection, bounds = signals.update(day, op, high, low, close)
        if last < paths[0].begin:
            continue
        common = (*bar[:7], None, False, None)
        inputs = {"filtered": bar}
        for name, side in (("channel", channel), ("expansion", expansion), ("rejection", rejection)):
            inputs[name] = (*common, side, bounds, 0)
        for path in paths:
            path.process(inputs[path.label], day, minute, signals.count >= 180 and liquid, cutoff)
    for path in paths:
        if path.accounts and path.accounts[-1].status == "pending":
            path.accounts[-1].end = last
    return [p for p in paths if p.accounts]


def audit(paths, folder, prefix):
    with (folder / f"{prefix}_exits.csv").open("w", encoding="utf-8", newline="") as file:
        out = csv.writer(file)
        out.writerow(("cost", "rule", "account", "entry_utc", "exit_utc", "entry_day_prague",
                      "exit_day_prague", "overnight", "exit_reason"))
        for p in paths:
            for index, a in enumerate(p.accounts, 1):
                for t in a.book.trades:
                    start, end = local_day(t.entry_utc), local_day(t.exit_utc)
                    reason = ("market_break" if t.exit_utc in p.break_exits else
                              "midpoint" if t.exit_utc in p.midpoint_exits else
                              "deadline" if t.exit_utc in p.deadlines else
                              "target" if t.exit_utc in a.target_exits else
                              p.planned_exits.get(t.exit_utc, "stop"))
                    out.writerow(("stress" if p.stress else "normal", p.label, index, t.entry_utc,
                                  t.exit_utc, start, end, int(start != end), reason))


def main(earlier=False, cost_filter=False, beijing=False):
    cutoff = midnight_utc(START)
    bars = takewhile(lambda b: b[0] < cutoff, rows()) if earlier else rows()
    warmup = "2010" if earlier else "2019"
    paths = simulate((bar for bar in bars if bar[0] >= warmup), "2011-01-01" if earlier else START,
                     cost_filter=cost_filter, beijing=beijing)
    if paths:
        folder = ROOT / "reports"
        folder.mkdir(parents=True, exist_ok=True)
        prefix = "m1_ftmo_intraday_earlier" if earlier else "m1_ftmo_intraday"
        if cost_filter:
            prefix += "_cost"
        if beijing:
            prefix += "_beijing"
        write(paths, folder, prefix)
        audit(paths, folder, prefix)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--earlier", action="store_true", help="Run 2011-2019 independently")
    parser.add_argument("--cost-filter", action="store_true", help="Require a 60-bar mean range of 4x costs")
    parser.add_argument("--beijing", action="store_true", help="Exit at 23:45 Beijing time")
    main(**vars(parser.parse_args()))
