"""Replay existing early entries by the path from the second pivot to the signal."""

import csv
from functools import partial

from .m1_pressure import Pressure, PressureReplay, ROOT, START, simulate, write
from .m1_pressure_windows import Windows


RULES = ("skip_near", "one", "repeat", "steady", "recovered", "context")


def classify(closes):
    """Input is signed cents, starting with the pivot close. Ties do not advance."""
    best = closes[0]
    records = 0
    setback = recovered = False
    for price in closes[1:]:
        if price > best:
            records += 1
            recovered |= setback
            best = price
        elif price < best and records:
            setback = True
    if records < 2:
        return "one"
    return "recovered" if recovered else "steady"


class FollowThrough(Pressure):
    def __init__(self, window=30, log=None):
        super().__init__(window)
        self.bars = []
        self.log = log
        self.last_spike = 0

    def update(self, stamp, high, low, close, moves, top, bottom, spread=0.20):
        signals = super().update(stamp, high, low, close, moves, top, bottom, spread)
        self.bars.append((stamp, round(low * 100), round(high * 100), round(close * 100)))
        prior = self.last_spike
        if signals.get("new_extreme", (None,))[0] == "spike":
            self.last_spike = signals["new_extreme"][1]
        if "skip" in signals:
            for name in RULES:
                signals[name] = signals["skip"]
        elif "near" in signals:
            order = signals["near"]
            _, side, stop, edge = order
            # The original setup expires on any revisit to the second low/high.
            # Its last matching bar must therefore be the already confirmed pivot.
            column = 1 if side > 0 else 2
            index = next((i for i in range(len(self.bars) - 2, -1, -1)
                          if self.bars[i][column] == round(stop * 100)), None)
            if index is None:
                return signals
            prices = [side * b[3] for b in self.bars[index:]]
            kind = classify(prices)
            signals[kind] = order
            if kind != "one":
                signals["repeat"] = order
            if kind != "one" or prior == side:
                signals["context"] = order
            if self.log:
                self.log.writerow((stamp, side, edge, stop, self.bars[index][0], kind, prior,
                                   " ".join(f"{side*x/100:.2f}" for x in prices)))
        return signals


class Study(PressureReplay):
    """Replay each rule once, including independent starts and a March exclusion."""
    def __init__(self, label, stress, start):
        super().__init__(label, stress, start)
        self.windows = Windows(label, stress, start) if start == START else None
        self.excluded = PressureReplay(label, stress, start) if start == START else None
        self.busy = True
        self.day = None

    def process(self, quote, signal, bounds, force):
        stamp = quote[0]
        self.last_quote_stamp = stamp
        if not signal and not self.busy and self.day == stamp[:10]:
            return
        self.day = stamp[:10]
        super().process(quote, signal, bounds, force)
        paths = [self]
        if self.windows:
            self.windows.process(quote, signal, bounds, force)
            if not stamp.startswith("2026-03"):
                self.excluded.process(quote, signal, bounds, force)
                paths.append(self.excluded)
        self.busy = bool(self.windows and self.windows.busy)
        for p in paths:
            a = p.accounts[-1]
            if a.status == "target_reached" or a.book.side or a.book.pending:
                self.busy = True


def main():
    folder = ROOT / "reports"
    folder.mkdir(parents=True, exist_ok=True)
    with (ROOT / "market" / "XAUUSD_M1_2016_2026.csv").open(encoding="utf-8") as f, (
        folder / "m1_follow_through_signals.csv"
    ).open("w", encoding="utf-8", newline="") as trace:
        reader = csv.reader(f)
        next(reader)
        log = csv.writer(trace)
        log.writerow(("signal_utc", "side", "edge", "stop", "pivot_utc", "kind", "prior_spike", "closes"))
        groups = simulate(reader, rules=RULES, detector=partial(FollowThrough, log=log), replay=Study)
    write_study(groups, folder, "m1_follow_through")


def write_study(groups, folder, prefix):
    if not groups:
        return
    for start, paths in groups.items():
        write(paths, folder, prefix + "_" + start, include_lots=True)
    excluded = [p.excluded for p in groups[START]]
    for study in groups[START]:
        a = study.excluded.accounts[-1]
        if a.status == "pending":
            a.end = study.last_quote_stamp
    write(excluded, folder, prefix + "_ex_march", include_lots=True)
    with (folder / (prefix + "_windows.csv")).open("w", encoding="utf-8", newline="") as f:
        out = csv.writer(f)
        out.writerow(("cost", "rule", "start_prague", "days", "status", "terminal_utc",
                      "peak_closed_gain", "end_gain", "max_daily_loss", "open_side"))
        for p in groups[START]:
            key = ("stress" if p.stress else "normal", p.label)
            out.writerows((*key, *r) for r in p.windows.results)


if __name__ == "__main__":
    main()
