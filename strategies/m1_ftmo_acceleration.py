"""Compare early intraday signals under unchanged single-account execution rules."""

import argparse
from collections import deque
from datetime import datetime, timedelta
from itertools import takewhile

from .m1_compression import Channel
from .m1_ftmo import PRAGUE
from .m1_ftmo_intraday import DailySignals, Intraday, audit, beijing_cutoff, covers_cost
from .m1_ftmo_pace import daily_audit, main as write_pace
from .m1_ftmo_sequence import START, midnight_utc, write
from .m1_ftmo_speed import Confirmation, write_milestones
from .m1_reclaim import ROOT, rows


COMBINATIONS = {
    "union": ("trend", "impulse"),
    "fast_union": ("impulse", "fast"),
    "all_signals": ("trend", "impulse", "fast"),
}
RULES = ("trend", "fast", "impulse", "tight", *COMBINATIONS)
MINUTE = timedelta(minutes=1)


class Acceleration:
    def __init__(self):
        self.last = None

    def update(self, now, high, low, close, spread, trend):
        if self.last is None or now.date() != self.last.date() or now - self.last != MINUTE:
            self.levels, self.stop = Channel(30), Channel(15)
            self.prices = deque(maxlen=10)
            self.widths = deque(maxlen=64)
            self.count = self.previous = 0
        self.last = now
        fast = impulse = 0
        if self.count >= 30:
            top, bottom = self.levels.bounds()
            side = 1 if close > top else -1 if close < bottom else 0
            if side == trend and side and side != self.previous:
                fast = side
                if len(self.widths) == 64 and self.accelerating(close, spread, side):
                    impulse = side
            self.previous = side
        self.levels.add(self.count, high, low)
        self.stop.add(self.count, high, low)
        self.prices.append(close)
        self.widths.append(high - low)
        self.count += 1
        return fast, impulse, self.stop.bounds()

    def accelerating(self, close, spread, side):
        # At t, baseline widths are t-64 through t-5, excluding all five impulse bars.
        average = sum(list(self.widths)[:60]) / 60
        prices = list(self.prices)
        move = side * (close - prices[5])
        prior_move = abs(prices[5] - prices[0])
        path = sum(abs(x - y) for x, y in zip(prices[5:], prices[6:] + [close]))
        return (move > 2 * prior_move and move >= 4 * average
                and move >= 20 * (spread + 0.10) and move >= 0.75 * path)


def frames(bars, begin, *, after_midnight=False):
    """Yield M1 quotes with signals usable only at their close."""
    signals, check, early = DailySignals(), Confirmation(), Acceleration()
    previous, spread = "", 0.20
    for stamp, op, high, low, close, ticks, points, _ in bars:
        if stamp <= previous:
            print("Non-increasing timestamp", stamp)
            yield None
            return
        op, high, low, close = float(op), float(high), float(low), float(close)
        new_spread = max(0.20, float(points) * 0.01)
        now = datetime.fromisoformat(stamp).astimezone(PRAGUE)
        day, minute = now.date().isoformat(), now.hour * 60 + now.minute
        cutoff = beijing_cutoff(now)
        if after_midnight and minute >= cutoff + 15:
            # Beijing has rolled over. The extended session ends at 03:45 Beijing.
            cutoff += 4 * 60
        elevated = len(signals.long) == 1440 and signals.recent * 24 > signals.total * 1.25
        liquid = covers_cost(signals.recent / 60, close, new_spread)
        _, expansion, rejection, trail = signals.update(day, op, high, low, close)
        _, trend = check.update(now, high, low, close, int(ticks), 0, None)
        fast, impulse, tight = early.update(now, high, low, close, new_spread, trend)
        original = expansion if liquid and expansion == trend else 0
        if stamp >= begin:
            ready = signals.count >= 180 and minute < cutoff - 1
            sides = {"trend": original, "fast": fast if elevated and liquid else 0,
                     "impulse": impulse, "tight": impulse}
            sources = {}
            if ready and (original or impulse or sides["fast"]):
                for name, candidates in COMBINATIONS.items():
                    for source in candidates:
                        if sides[source]:
                            sources[name] = source
                            sides[name] = sides[source]
                            break
            common = (stamp, op, high, low, close, spread, new_spread, None, False, None)
            yield common, day, minute, ready, cutoff, sides, sources, trail, tight, rejection if liquid else 0
        previous, spread = stamp, new_spread


def simulate(bars, start=START):
    paths = [Intraday(name, stress, start) for stress in (False, True) for name in RULES]
    for frame in frames(bars, paths[0].begin):
        if frame is None:
            return None
        common, day, minute, ready, cutoff, sides, sources, trail, tight, _ = frame
        previous = stamp = common[0]
        for p in paths:
            a = p.accounts[-1] if p.accounts else None
            side = sides.get(p.label, 0) if ready else 0
            if (not side and a and a.status != "target_reached" and not a.book.side
                    and not a.book.pending and (p.recent_base is not None or stamp < p.recent_begin)):
                continue
            bounds = tight if p.label == "tight" else trail
            p.process((*common, side, bounds, 0), day, minute, ready, cutoff)
            current = p.accounts[-1]
            if current.book.pending:
                current.source = sources.get(p.label, p.label)
    for p in paths:
        if p.accounts and p.accounts[-1].status == "pending":
            p.accounts[-1].end = previous
    return [p for p in paths if p.accounts]


def main(earlier=False):
    start = "2011-01-01" if earlier else START
    cutoff = midnight_utc(START)
    bars = takewhile(lambda b: b[0] < cutoff, rows()) if earlier else rows()
    warmup = "2010" if earlier else "2019"
    paths = simulate((b for b in bars if b[0] >= warmup), start)
    if not paths:
        return
    folder = ROOT / "reports"
    folder.mkdir(parents=True, exist_ok=True)
    prefix = "m1_ftmo_acceleration" + ("_earlier" if earlier else "")
    write(paths, folder, prefix)
    audit(paths, folder, prefix)
    write_milestones(paths, folder, prefix)
    write_pace(prefix, start)
    daily_audit(prefix)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--earlier", action="store_true", help="Independently replay 2011-2019")
    main(parser.parse_args().earlier)
