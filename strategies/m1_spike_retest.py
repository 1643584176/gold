"""Compare skipping an unusually wide breakout with waiting for a test of the old level."""

import csv
from typing import NamedTuple

from .m1_spike_response import ROOT, Replay, Response, simulate, write


RULES = ("skip", "wait", "first", "resume", "reverse", "both", "held", "reclaimed",
         "lost_test", "protect")


class Watch(NamedTuple):
    origin: str
    side: int
    level: float
    stop: float


class TestBar(NamedTuple):
    stamp: str
    high: float
    low: float
    held: bool


class Retest(Response):
    def __init__(self, window=30):
        super().__init__(window)
        self.watch = self.test = None

    def update(self, stamp, high, low, close, moves, top, bottom, spread=0.20):
        result = super().update(stamp, high, low, close, moves, top, bottom, spread)
        if "new_extreme" in moves:
            self.watch = self.test = None
            if "skip" in result:
                # Non-spike orders are identical for all alternative accounts.
                for name in RULES:
                    result[name] = result["skip"]
            else:
                _, side, stop = moves["new_extreme"]
                self.watch = Watch(stamp, side, top if side > 0 else bottom, stop)
            return result
        if not self.watch:
            return result
        origin, side, level, stop = self.watch
        if (low <= stop if side > 0 else high >= stop):
            self.watch = self.test = None
            return result
        if self.test is None:
            if low <= level <= high:
                self.test = TestBar(stamp, high, low, side * (close - level) > 0)
                if close != level:
                    d = 1 if close > level else -1
                    result["first"] = ("first@" + origin, d, low if d > 0 else high)
            elif side * (close - level) < 0:
                # A gap across the level is not an observed test.
                self.watch = None
            return result
        test = self.test
        if test.low <= close <= test.high:
            return result
        d = 1 if close > test.high else -1
        kind = ("held" if test.held else "reclaimed") if d == side else "reverse"
        order = (f"{kind}@{origin}@{test.stamp}", d, test.low if d > 0 else test.high)
        result["both"] = result[kind] = order
        if d == side:
            result["resume"] = order
            result["lost_test"] = (*order, test.high if d > 0 else test.low)
            result["protect"] = order
        self.watch = self.test = None
        return result


class RetestReplay(Replay):
    """Only change exits on trades added by the retest, leaving normal signals alone."""
    def process(self, quote, signal, bounds, force):
        super().process(quote, signal, bounds, force)
        if self.label not in ("lost_test", "protect") or not self.accounts:
            return
        a = self.accounts[-1]
        book = a.book
        if a.status != "pending" or not a.source.startswith(("held@", "reclaimed@")):
            return
        if self.label == "lost_test" and book.pending and signal:
            self.edge = signal[3]
        if not book.side:
            return
        if self.label == "lost_test":
            self.exit_next = book.side * (quote[4] - self.edge) <= 0
        else:
            # A new stop is available only after this minute has finished.
            mark = quote[4] + (quote[6] if book.side < 0 else 0)
            if book.side * (mark - book.entry) >= book.risk:
                offset = book.slip + 2 * a.commission / a.ounces
                target = round(book.entry + book.side * offset, 2)
                if book.side > 0:
                    book.stop = max(book.stop, target)
                else:
                    book.stop = min(book.stop, target)


def main():
    folder = ROOT / "reports"
    folder.mkdir(parents=True, exist_ok=True)
    with (ROOT / "market" / "XAUUSD_M1_2016_2026.csv").open(encoding="utf-8") as f:
        reader = csv.reader(f)
        next(reader)
        groups = simulate(reader, rules=RULES, detector=Retest, replay=RetestReplay)
    for start, paths in groups.items():
        write([p for p in paths if p.accounts], folder, "m1_spike_retest_" + start, include_lots=True)


if __name__ == "__main__":
    main()
