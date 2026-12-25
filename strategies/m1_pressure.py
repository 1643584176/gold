"""Test entries on shallower pullbacks before a known XAUUSD M1 extreme breaks."""

import argparse
import csv
from typing import NamedTuple

from .m1_spike_response import ROOT, START, Replay, Response, simulate, write


RULES = ("skip", "early", "after", "near", "room", "skip_early", "skip_after",
         "skip_near", "skip_room")


class Setup(NamedTuple):
    edge: int
    trigger: int
    stop: int


class Approach:
    """Use signed cents. In this coordinate system both directions approach a high."""
    def __init__(self, side):
        self.side = side
        self.edge = self.last = self.prev_low = None
        self.first = self.bounce = self.setup = self.armed = None
        self.used = False

    def update(self, high, low, close, eligible, min_depth):
        event = None
        if self.armed and (low <= self.armed.stop or high > self.armed.edge):
            if low > self.armed.stop and close > self.armed.edge:
                event = ("after", self.armed)
            self.armed = None
        if self.edge is None or high > self.edge:
            self.edge = high
            self.first = self.bounce = self.setup = None
            self.prev_low = self.last = None
            self.used = False
            return event
        if self.used:
            return None

        # Only the next completed bar confirms a local low. The bounce excludes
        # both low bars, whose internal high/low ordering is unknown.
        if self.last is not None:
            h, l = self.last
            if self.prev_low is not None and l < self.prev_low and l < low:
                self.setup = None
                if (self.first is not None and l > self.first and self.bounce is not None
                        and l < self.bounce < self.edge and self.edge - self.first >= min_depth):
                    self.setup = Setup(self.edge, self.bounce, l)
                self.first, self.bounce = l, None
            elif self.first is not None:
                self.bounce = h if self.bounce is None else max(self.bounce, h)
            self.prev_low = l
        self.last = high, low

        if self.first is not None and low <= self.first:
            self.first = self.bounce = None
        if self.setup and low <= self.setup.stop:
            self.setup = None
        if self.setup and close > self.setup.trigger:
            if eligible and high < self.edge:
                self.armed = self.setup
                self.used = True
                event = ("early", self.setup)
            self.setup = None
        return event


class Pressure(Response):
    def __init__(self, window=30):
        super().__init__(window)
        self.up, self.down = Approach(1), Approach(-1)

    def update(self, stamp, high, low, close, moves, top, bottom, spread=0.20):
        h, l, c = (round(x * 100) for x in (high, low, close))
        eligible = len(self.widths) == self.widths.maxlen and h - l <= max(self.widths)
        result = super().update(stamp, high, low, close, moves, top, bottom)
        floor = round(2000 * (spread + 0.10))
        events = []
        for state, upper, lower, price in ((self.up, h, l, c), (self.down, -l, -h, -c)):
            event = state.update(upper, lower, price, eligible, floor)
            if event:
                kind, setup = event
                d = state.side
                edge, stop = d * setup.edge / 100, d * setup.stop / 100
                events.append((kind, (f"{kind}@{edge:.2f}", d, stop, edge)))
        if len(events) == 1:
            name, order = events[0]
            result[name] = order
            if name == "early":
                # Freeze the comparison at signal close, before any entry quote.
                _, side, stop, edge = order
                gap = side * (round(edge * 100) - c)
                risk = side * (c - round(stop * 100))
                result["near" if gap <= risk else "room"] = order
        for name in ("early", "after", "near", "room"):
            result["skip_" + name] = result.get("skip") or result.get(name)
        return result


class PressureReplay(Replay):
    def process(self, quote, signal, bounds, force):
        a = self.accounts[-1] if self.accounts else None
        if a and a.book.pending and a.source.startswith("early@"):
            side = a.book.pending[1]
            fill = quote[1] + (quote[5] if side > 0 else 0) + side * a.book.slip
            if side * (fill - self.edge) >= 0:
                a.book.pending = None
        super().process(quote, signal, bounds, force)
        if signal and signal[0].startswith("early@") and self.accounts[-1].book.pending:
            self.edge = signal[3]


def main(exclude_march=False):
    folder = ROOT / "reports"
    folder.mkdir(parents=True, exist_ok=True)
    with (ROOT / "market" / "XAUUSD_M1_2016_2026.csv").open(encoding="utf-8") as f:
        reader = csv.reader(f)
        next(reader)
        if exclude_march:
            bars = (r for r in reader if not r[0].startswith("2026-03"))
            groups = simulate(bars, (START,), rules=("skip", "skip_near"),
                              detector=Pressure, replay=PressureReplay)
        else:
            groups = simulate(reader, rules=RULES, detector=Pressure, replay=PressureReplay)
    for start, paths in groups.items():
        suffix = "ex_march" if exclude_march else start
        write([p for p in paths if p.accounts], folder, "m1_pressure_" + suffix, include_lots=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--exclude-march", action="store_true", help="Omit March 2026 from the replay")
    main(**vars(parser.parse_args()))
