"""Compare a running extreme with already confirmed local peaks and troughs."""

import csv
from functools import partial

from .m1_follow_through import FollowThrough, Study, classify, write_study
from .m1_pressure import Approach, ROOT, simulate


RULES = ("skip", "repeat", "local", "inside_only", "combined", "agree")


class Peaks:
    """Run the original approach once per confirmed peak in signed cents."""

    def __init__(self, side):
        self.side = side
        self.previous = self.last = None
        self.active = []

    def update(self, i, high, low, close, eligible, floor):
        # A peak cannot be known until the right neighbour closes. Start its
        # pullback history with that neighbour, just as for a running high.
        if self.previous is not None and self.previous < self.last > high:
            state = Approach(self.side)
            state.edge = self.last
            self.active.append((i - 1, state))
        self.previous, self.last = self.last, high
        survivors = []
        choice = None
        for origin, state in self.active:
            if high > state.edge:
                continue
            event = state.update(high, low, close, eligible, floor)
            if not state.used:
                survivors.append((origin, state))
            elif event:
                setup = event[1]
                if setup.edge - close <= close - setup.stop:
                    # Newest qualifying reference wins. No later retries on
                    # a used peak, even if the entry or follow-through fails.
                    choice = origin, setup
        self.active = survivors
        return choice


class LocalLevels(FollowThrough):
    def __init__(self, window=30, log=None):
        super().__init__(window)
        self.peaks = Peaks(1), Peaks(-1)
        self.trace = log

    def update(self, stamp, high, low, close, moves, top, bottom, spread=0.20):
        eligible = (len(self.widths) == self.widths.maxlen and
                    round((high - low) * 100) <= max(self.widths))
        orders = super().update(stamp, high, low, close, moves, top, bottom, spread)
        _, l, h, c = self.bars[-1]
        floor = round(2000 * (spread + 0.10))
        picks = []
        for state, hi, lo, price in ((self.peaks[0], h, l, c), (self.peaks[1], -l, -h, -c)):
            pick = state.update(len(self.bars) - 1, hi, lo, price, eligible, floor)
            if pick:
                picks.append((state.side, *pick))
        if "skip" in orders:
            for rule in ("local", "combined", "agree"):
                orders[rule] = orders["skip"]
            return orders
        baseline = orders.get("repeat")
        if baseline:
            orders["combined"] = baseline
        if len(picks) != 1:
            return orders
        side, origin, setup = picks[0]
        column = 1 if side > 0 else 2
        # A revisit to the pivot would already have invalidated this setup.
        pivot = next(j for j in range(len(self.bars) - 2, origin, -1)
                     if side * self.bars[j][column] == setup.stop)
        kind = classify([side * b[3] for b in self.bars[pivot:]])
        if kind == "one":
            return orders
        edge, stop = side * setup.edge / 100, side * setup.stop / 100
        order = (f"early@{edge:.2f}", side, stop, edge)
        orders["local"] = order
        outer = self.up.edge if side > 0 else self.down.edge
        if setup.edge < outer:
            orders["inside_only"] = order
        if baseline == order:
            orders["agree"] = order
        if not baseline:
            orders["combined"] = order
        elif baseline[1] != side:
            del orders["combined"]
        if self.trace:
            self.trace.writerow((stamp, side, self.bars[origin][0], self.bars[origin + 1][0],
                                 edge, side * outer / 100, self.bars[pivot][0], stop,
                                 side * setup.trigger / 100, close, kind, baseline == order))
        return orders


def main():
    folder = ROOT / "reports"
    folder.mkdir(parents=True, exist_ok=True)
    with (ROOT / "market" / "XAUUSD_M1_2016_2026.csv").open(encoding="utf-8") as f, (
        folder / "m1_local_levels_signals.csv"
    ).open("w", encoding="utf-8", newline="") as trace:
        reader = csv.reader(f)
        next(reader)
        log = csv.writer(trace)
        log.writerow(("signal_utc", "side", "level_utc", "confirmed_by_bar_utc", "local_level",
                      "segment_level", "pivot_utc", "stop", "trigger", "close", "kind", "agrees"))
        groups = simulate(reader, rules=RULES, detector=partial(LocalLevels, log=log), replay=Study)
    write_study(groups, folder, "m1_local_levels")


if __name__ == "__main__":
    main()
