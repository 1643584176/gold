"""Compare two reference prices after a failed intraday expansion, using only M1 quotes."""

import csv
from datetime import datetime

from .m1_compression import Channel
from .m1_ftmo_breaks import CALENDAR, MINUTE
from .m1_second_attempt import Expansion, RECENT, ROOT, Replay, START, write


class Retest:
    """One hypothetical chaser. No real order is placed when this watch is created."""
    def __init__(self, stamp, signal):
        _, self.side, self.stop, self.level = signal
        self.origin = stamp
        self.anchor = self.inside = None
        self.pending = {"level", "cost"}
        self.active = True

    def update(self, quote):
        stamp, op, high, low, close, spread, _ = quote
        d = self.side
        if self.anchor is None:
            # Frozen, round-trip cost proxy in bid prices for both execution scenarios.
            self.anchor = round(op + d * (spread + 0.10), 2)
            if d * (op - self.level) <= 0:
                self.active = False
        if not self.active:
            return {}
        if (low <= self.stop if d > 0 else high >= self.stop):
            self.active = False
            if self.inside is None or close == self.stop:
                return {}
            side = 1 if close > self.stop else -1
            state = "recover" if side == d else "flush"
            return {"stop": (state, side, low if side > 0 else high)}
        if self.inside is None:
            if d * (close - self.level) < 0:
                self.inside = stamp
                self.top, self.bottom = high, low
            return {}
        self.top, self.bottom = max(self.top, high), min(self.bottom, low)
        found = {}
        for name, price in (("level", self.level), ("cost", self.anchor)):
            if name not in self.pending or (high < price if d > 0 else low > price):
                continue
            self.pending.remove(name)
            if close == price:
                continue
            side = 1 if close > price else -1
            state = "reclaim" if side == d else "reject"
            found[name] = (state, side, self.bottom if side > 0 else self.top)
        # Even after both retests, watch for the first breach of the original stop.
        return found


RULES = ("new_extreme", "level", "cost", "cost_reclaim", "cost_reject",
         "stop", "stop_recover", "stop_flush", "combined", "strict_recover", "strict_combined")


def simulate(rows, log):
    groups = {start: [Replay(label, stress, start) for stress in (False, True)
                      for label in RULES] for start in (START, RECENT)}
    previous, watch, spread, last = None, None, 0.20, ""
    for stamp, op, high, low, close, _, raw_spread, *_ in rows:
        if stamp[:10] < START:
            continue
        if stamp <= last:
            print("Non-increasing timestamp", stamp)
            return {}
        last = stamp
        # If the exact cutoff quote is missing, use the first available quote after it.
        if stamp[11:16] > "15:45" and previous is None:
            continue
        now = datetime.fromisoformat(stamp)
        if previous is None or now - previous != MINUTE or now.date() != previous.date():
            watch, expansion, trail, n = None, Expansion(), Channel(30), 0
            paths = [p for start, group in groups.items() if stamp[:10] >= start for p in group]
        high, low, close = float(high), float(low), float(close)
        new_spread = max(0.20, int(raw_spread) / 100)
        quote = (stamp, float(op), high, low, close, spread, new_spread)
        spread = new_spread
        force = stamp[11:16] >= "15:45" or CALENDAR.phase(stamp) != "open"
        previous = None if force else now
        trail.add(n, high, low)
        n += 1
        bounds = trail.bounds()
        signals = {}
        if not force:
            if watch:
                for name, signal in watch.update(quote).items():
                    signals[name] = signal
                    if name in ("cost", "stop"):
                        signals[name + "_" + signal[0]] = signal
                    # Drop first contacts that only matched the extreme to the cent.
                    if signal[0] == "recover" and signal[2] != watch.stop:
                        signals["strict_recover"] = signal
                    log.writerow((watch.origin, watch.side, watch.level, watch.anchor, watch.inside,
                                  stamp, name, watch.stop, close, *signal))
                if not watch.active:
                    watch = None
            moves = expansion.update(high, low, close, new_spread)
            if "new_extreme" in moves:
                signals["new_extreme"] = moves["new_extreme"]
                watch = Retest(stamp, moves["lost_level"])
            # One book. A fresh breakout takes precedence over a simultaneous recovery.
            signals["combined"] = signals.get("new_extreme") or signals.get("stop_recover")
            signals["strict_combined"] = signals.get("new_extreme") or signals.get("strict_recover")
        for path in paths:
            path.process(quote, signals.get(path.label), bounds, force)
    for paths in groups.values():
        for path in paths:
            if path.accounts and path.accounts[-1].status == "pending":
                path.accounts[-1].end = last
    return groups


def main():
    folder = ROOT / "reports"
    folder.mkdir(parents=True, exist_ok=True)
    with (ROOT / "market" / "XAUUSD_M1_2016_2026.csv").open(encoding="utf-8") as f, (
        folder / "m1_break_even_signals.csv"
    ).open("w", newline="", encoding="utf-8") as events:
        reader = csv.reader(f)
        next(reader)
        log = csv.writer(events)
        log.writerow(("breakout_utc", "breakout_side", "level", "proxy", "inside_utc",
                      "signal_utc", "reference", "original_stop", "close", "state", "side", "stop"))
        groups = simulate(reader, log)
    for start, paths in groups.items():
        write([p for p in paths if p.accounts], folder, "m1_break_even_" + start, include_lots=True)


if __name__ == "__main__":
    main()
