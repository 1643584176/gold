"""Test how to react to unusually wide M1 bars. No participant identities are inferred."""

import csv
from collections import deque
from datetime import datetime

from .m1_compression import Channel
from .m1_ftmo_breaks import CALENDAR, MINUTE
from .m1_second_attempt import Expansion, RECENT, ROOT, Replay, START, write


RULES = ("new_extreme", "skip", "wait", "fade", "failed", "skip15", "skip60")


class Response:
    def __init__(self, window=30):
        self.widths = deque(maxlen=window)
        self.pending = None

    def update(self, stamp, high, low, close, moves, top, bottom, spread=0.20):
        width = round((high - low) * 100)
        wide = len(self.widths) == self.widths.maxlen and width > max(self.widths)
        self.widths.append(width)
        result = {}
        fresh = moves.get("new_extreme")
        if fresh:
            self.pending = None
            if wide:
                self.pending = (stamp, high, low, fresh)
                result["new_extreme"] = ("spike", *fresh[1:])
            else:
                result["new_extreme"] = result["skip"] = result["wait"] = fresh
        elif self.pending:
            origin, upper, lower, signal = self.pending
            if close > upper or close < lower:
                side = 1 if close > upper else -1
                if side == signal[1]:
                    result["wait"] = ("confirmed@" + origin, side, signal[2])
                else:
                    result["failed"] = ("failed@" + origin, side, lower if side > 0 else upper)
                self.pending = None
        if wide and bottom < close < top and (high > top) != (low < bottom):
            side = -1 if high > top else 1
            result["fade"] = ("fade", side, low if side > 0 else high)
        return result


def simulate(rows, starts=(START, RECENT), *, rules=RULES, detector=Response, replay=Replay):
    groups = {start: [replay(label, stress, start) for stress in (False, True)
                      for label in rules] for start in starts}
    previous, spread, last = None, 0.20, ""
    for stamp, op, high, low, close, _, raw_spread, *_ in rows:
        if stamp[:10] < min(starts):
            continue
        if stamp <= last:
            print("Non-increasing timestamp", stamp)
            return {}
        last = stamp
        if stamp[11:16] > "15:45" and previous is None:
            continue
        now = datetime.fromisoformat(stamp)
        if previous is None or now - previous != MINUTE or now.date() != previous.date():
            signals, expansion, trail, n = detector(), Expansion(), Channel(30), 0
            alternate = {k: deque(maxlen=k) for k in (15, 60) if f"skip{k}" in rules}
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
        orders = {}
        if not force:
            top, bottom = expansion.top, expansion.bottom
            moves = expansion.update(high, low, close, new_spread)
            orders = signals.update(stamp, high, low, close, moves, top, bottom, spread=new_spread)
            width = round((high - low) * 100)
            for k, history in alternate.items():
                # Keep all baseline entries while the longer window is warming up.
                if "new_extreme" in moves and (len(history) < k or width <= max(history)):
                    orders[f"skip{k}"] = moves["new_extreme"]
                history.append(width)
        for path in paths:
            path.process(quote, orders.get(path.label), bounds, force)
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
        write([p for p in paths if p.accounts], folder, "m1_spike_response_" + start, include_lots=True)


if __name__ == "__main__":
    main()
