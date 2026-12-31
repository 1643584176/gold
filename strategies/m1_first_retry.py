"""Test a second attempt at the frozen momentum trigger on days without an early order."""
from collections import Counter, deque
from datetime import date

import numpy as np

from .m1_accounts import limited
from .m1_baseline import adjust
from .m1_bollinger_replay import replay
from .m1_distribution_shift import regular_path
from .m1_execution import annotated, rebuild, valid
from .m1_fixed_clock import read, write
from .m1_market import get_day, prefix
from .m1_setup import History, choices, direction_at, entries, gates, location, observation
from .m1_ten_year import PERIOD


MODES = ("base", "reverse", "skip", "confirm", "resolve")


def boundary(q, k, side):
    """Least qualifying close in signed cents, holding the original anchors fixed."""
    lo, hi = side * int(q.op[k-120]), side * int(q.close[k-1])
    if direction_at(q, k, side * hi) != side:
        return None
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if direction_at(q, k, side * mid) == side:
            hi = mid
        else:
            lo = mid
    return side * hi


def attempt(prices, line, side):
    """Only compare past closes with today's line at decision time, never backdate it."""
    signed = side * prices
    inside = signed >= side * line
    lost = np.flatnonzero(inside[:-1] & ~inside[1:])
    if not lost.size:
        return "first", None
    end = int(lost[-1])
    peak = int(signed[:end+1].max())
    floor = int(signed[end+1:].min())
    if signed[-1] > peak:
        return "cleared", None
    return "retry", (side * peak, side * floor)


def breakout(day, k, side, edges, both):
    """Only a closed break can authorize a trade. A quote gap cancels the wait."""
    high, low = edges
    for j in range(k, day.cutoff-1):
        if day.times[j+1] - day.times[j] != 1:
            break
        close = int(day.q.close[j])
        if side * (close - high) > 0:
            return j+1, side
        if both and side * (close - low) < 0:
            return j+1, -side
    return None


def trace(day, history, raw, actual):
    """Reconstruct the signal order. Later displaced instructions are for audit only."""
    ref = observation(day, history)
    if not ref or observation(prefix(day, ref[0]), history) != ref:
        return None
    k, side, source, _, action = ref
    direction = side if action == "follow" else -side
    at, selected, origin = k, direction, source
    crest = entries(prefix(day, k), 12, 1, detail=True).get("above_crest")
    if crest is not None:
        at, selected, origin = crest, 1, "crest"
    event = choices(prefix(day, at)).get("break")
    if event and event.k < at and event.side == 1:
        use = gates(location(prefix(day, event.k).q, event, [r[1:] for r in history.daily[-3:]]), 1)
        if use["center"] or use["trend"]:
            at, selected, origin = event.k, 1, "pivot"
    i, final = actual[:2]
    if (at, selected) != raw[:2] or i < at or selected != final:
        return None
    stamps = day.q.stamps
    info = dict(initial=stamps[k], source=source, side=side, corrected=direction,
                crest=stamps[crest] if crest is not None else None, origin=origin,
                chosen=stamps[at], entry=stamps[i], final=final, state="other")
    if origin not in ("price", "rolling") or final != side:
        return info
    # At this point k <= i. Only use prices known by the actual order.
    view = prefix(day, i)
    line = boundary(view.q, k, side)
    if line is None or direction_at(view.q, k, line-side) == side:
        return None
    state, edges = attempt(view.q.close[k-120:k], line, side)
    info.update(line=line, state=state, edges=edges)
    if edges and i > k:
        later = side * view.q.close[k:i]
        if (np.any(later < side * line) or np.any(later > side * edges[0])
                or view.times[i] - view.times[k] != i-k):
            info["state"] = "changed"
    return info


class Planner:
    def __init__(self):
        self.source = read("base_ten_plans")
        self.history, self.delays, self.events = History(), deque(maxlen=20), {}
        idx = read("quote_index")["days"]
        for d in sorted(idx):
            if d >= PERIOD[2]:
                break
            self.advance(get_day(d, idx))

    def advance(self, day):
        self.history.close(date.fromisoformat(day.date), day.q.op[0], day.q.close[-1])

    def __call__(self, day, base, distance):
        paths, counts = dict.fromkeys(MODES, base), Counter()
        row = self.source[day.date]
        raw = rebuild(day, row["base"])
        if not raw:
            return None
        if day.times[base[0][0]] >= 360:
            info = trace(day, self.history, raw[0], base[0])
            if info is None:
                print("First order mismatch", day.date, flush=True)
                return None
            self.events[day.date] = info
            counts[info["state"]] += 1
            if info["state"] == "retry":
                i, side = base[0][:2]
                delay = (day.date >= "2023-01-01" and len(self.delays) == 20
                         and sum(self.delays) > max(0, max(self.delays)))
                paths["skip"] = ()
                for mode in ("reverse", "confirm", "resolve"):
                    if mode == "reverse":
                        slot = i, -side
                    else:
                        args = i, side, info["edges"], mode == "resolve"
                        slot = breakout(day, *args)
                        if slot and breakout(prefix(day, slot[0]), *args) != slot:
                            return None
                    seq = regular_path(day, None, *slot, delay) if slot else ()
                    if slot and (not seq or seq[0][:2] != slot or not all(map(valid, seq))):
                        print("Replacement mismatch", day.date, mode, flush=True)
                        return None
                    paths[mode] = seq
                info["orders"] = {m: annotated(day, seq) for m, seq in paths.items()}
        if adjust(day, raw, self.delays) != row:
            return None
        self.advance(day)
        primary = {m: limited(day, seq) if seq else () for m, seq in paths.items()}
        return paths, {m: {} for m in MODES}, primary, {}, counts


def run():
    planner = Planner()
    name = replay((*PERIOD, 0), study="first_retry", modes=MODES, builder=planner)
    if not name:
        return None
    for mode, log in read(name+"_trades").items():
        for trade in log:
            event = planner.events.get(trade["entry"][:10])
            if not event or "orders" not in event:
                continue
            fills = event.setdefault("fills", {}).setdefault(mode, [])
            expected = event["orders"][mode]
            if len(fills) >= len(expected):
                return None
            order = expected[len(fills)]
            if ((trade["entry"], trade["side"]) != (order[0], order[2])
                    or (trade["ounces"] == 20 and trade["stop"] != order[5])):
                return None
            fills.append([trade["ounces"], trade["pnl"]])
    write(name+"_events", planner.events)
    return name


if __name__ == "__main__":
    print(run())
