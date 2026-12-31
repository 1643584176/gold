"""Independent, explicitly assumed EA-style scenarios. No terminal or broker access."""
import csv
from bisect import bisect_left, bisect_right
from collections import Counter
from datetime import datetime, timedelta, timezone
from zoneinfo import ZoneInfo

import numpy as np

from .m1_accounts import limited
from .m1_bollinger_replay import CachedBook, replay
from .m1_execution import cut, order, valid
from .m1_fixed_clock import write
from .m1_market import DATA, prefix
from .m1_recent import PERIOD
from .m1_six_exits import GridBook


MODES = ("base", "trend", "grid", "tight", "basket")
NAME = "ea_models_recent_0_"
LONDON = ZoneInfo("Europe/London")


def references():
    """UTC H1 values become visible at bar end. Closed holidays do not form D1 anchors."""
    times, hourly, daily = [], [], {}
    ranges, last, ema = [], None, None
    for tf in ("H1", "D1"):
        path = DATA/"market"/f"XAUUSD_{tf}_2016_2026.csv"
        with path.open(encoding="utf-8", newline="") as f:
            for row in csv.DictReader(f):
                stamp = row["time_utc"]
                if not PERIOD[1] <= stamp[:10] < PERIOD[3] or int(row["tick_volume"]) <= 1:
                    continue
                h, l, c = [round(float(row[k])*100) for k in ("high", "low", "close")]
                if tf == "D1":
                    daily[stamp[:10]] = c
                    continue
                ranges.append(h-l if last is None else max(h, last)-min(l, last))
                last = c
                ema = c if ema is None else (19*ema+2*c)/21
                if len(ranges) >= 20:
                    times.append((datetime.fromisoformat(stamp)+timedelta(hours=1)).isoformat())
                    hourly.append(((sum(ranges[-14:])+13)//14, round(ema), c))
    return times, hourly, daily


def context(day, refs):
    times, hourly, daily = refs
    dates = list(daily)
    pos = bisect_left(dates, day.date)-1
    if pos < 0:
        return None
    levels = []
    for h in range(25):
        stamp = datetime.fromisoformat(day.date).replace(tzinfo=timezone.utc)+timedelta(hours=h)
        k = bisect_right(times, stamp.isoformat())-1
        if k < 0:
            return None
        levels.append(hourly[k])
    return daily[dates[pos]], levels


class Pivots:
    """Confirm alternating extremes only after a price reversal of the frozen width."""
    def __init__(self, p, width):
        self.hi = self.lo = p
        self.width = width
        self.side = 0
        self.highs, self.lows = [], []
        self.pending = {}

    def observe(self, p, width):
        self.hi, self.lo = max(p, self.hi), min(p, self.lo)
        if self.side != 1 and p-self.lo >= self.width:
            self.lows.append(self.lo)
            self.pending[-1] = self.lo
            self.side, self.hi, self.width = 1, p, width
            return 1
        if self.side != -1 and self.hi-p >= self.width:
            self.highs.append(self.hi)
            self.pending[1] = self.hi
            self.side, self.lo, self.width = -1, p, width
            return -1
        return 0


def signals(day, ctx, *, trend_choices=None):
    prev, levels = ctx
    london = datetime.fromisoformat(day.date).replace(hour=8, tzinfo=LONDON)
    boundary = london.astimezone(timezone.utc).hour*60
    q, clock = day.q, day.times.tolist()
    closes, highs, lows = q.close.tolist(), q.high.tolist(), q.low.tolist()
    rows = {k: {} for k in ("trend", "grid", "basket")}
    grid = levels[0][0]
    for j in range(min(len(closes), day.cutoff-1)):
        p, t = closes[j], clock[j]
        atr, ema, h1 = levels[(t+1)//60]
        small = max(60, atr//2)
        if not j or t-clock[j-1] != 1:
            swings, anchor, unit = Pivots(p, atr), p, small
            used, london_levels = set(), {}
            continue
        if clock[j-1] < boundary <= t:
            london_levels = dict(swings.pending)
        k = j+1
        tradable = clock[k]-t == 1
        turn = swings.observe(p, atr)
        bias = (h1 > ema)-(h1 < ema)
        # Simultaneous setups use London, classic, swing, then wick rejection.
        choices = []
        for s, barrier in list(london_levels.items()):
            if s*(p-barrier) > 0:
                choices.append(("London", s, atr))
                london_levels.clear()
                break
        for s, barrier in list(swings.pending.items()):
            if s*(p-barrier) > 0:
                if s == bias:
                    choices.append(("break", s, atr))
                del swings.pending[s]
        series = swings.lows if turn == 1 else swings.highs
        if turn and turn == bias and len(series) >= 2 and turn*(series[-1]-series[-2]) > 0:
            choices.append(("swing", turn, 2*atr))
        barrier = swings.pending.get(-bias)
        if barrier is not None and (bias, barrier) not in used:
            wick = lows[j] if bias > 0 else highs[j]
            if bias*(wick-barrier) < 0 < bias*(p-barrier):
                choices.append(("wick", bias, small))
                used.add((bias, barrier))
        if choices and tradable:
            rows["trend"][k] = choices[0]
            if trend_choices is not None:
                trend_choices[k] = tuple(choices)
        # The execution model decides whether an outward crossing can add a layer.
        level = abs(p-prev)//grid
        if tradable and 1 <= level <= 5:
            s = 1 if p < prev else -1
            if s*(closes[j-1]-prev) > -level*grid:
                rows["grid"][k] = ("grid"+str(level), s, 2*grid)
        if abs(p-anchor) >= unit:
            if tradable:
                rows["basket"][k] = ("fade", 1 if p < anchor else -1, 5*unit)
            anchor, unit = p, small
    return rows


def basket_exit(day, tr, unit):
    """Equal initial pair on paper, remove the matched legs from exposure, retain costs.

    Additional hypothetical adverse fills use 1, 2, 2 and 3. The real holding
    always stays at 20 oz. At the fifth step the protective stop flattens it.
    """
    i, s, entry, _, end = tr[:5]
    q = day.q
    weight, total = 1, entry
    locked = 2*(int(q.spread[i-1])+40)
    sizes = (1, 2, 2, 3)
    layers = 0
    for j in range(i, end):
        if day.times[j+1]-day.times[j] != 1:
            break
        bid, spread = int(q.close[j]), int(q.spread[j])
        liquidation = bid+(spread if s < 0 else 0)
        if s*(liquidation*weight-total)-30*weight >= locked+unit//2:
            return j+1, layers
        if layers < len(sizes) and s*(bid-int(q.close[i-1])) <= -(layers+1)*unit:
            # Queue one virtual order; do not inspect an unobserved opening for a decision.
            if j+1 >= end:
                break
            size = sizes[layers]
            fill = int(q.op[j+1])+(spread if s > 0 else 0)+s*10
            total += size*fill
            weight += size
            layers += 1
    return None, layers


def trade_for(day, k, spec):
    label, s, distance = spec
    tr = order(day, k, s, distance=distance)
    if not valid(tr):
        return None
    layers = 0
    if label == "fade":
        at, layers = basket_exit(day, tr, distance//5)
        if at is not None and basket_exit(prefix(day, at), (*tr[:4], at), distance//5)[0] != at:
            return None
    else:
        target = 60 if label.startswith("tight") else distance//2 if label.startswith("grid") else distance
        hits = np.flatnonzero(tr[7] >= target*20)
        at = k+int(hits[0])+1 if hits.size else None
    return (tr if at is None else cut(tr, at)), layers


def schedule(day, events, regular, fills):
    plan, log = [], {}
    for k, spec in events.items():
        if (regular and day.times[k] < 360) or (plan and k <= plan[-1][4]):
            continue
        if (k, spec) not in fills:
            fills[k, spec] = trade_for(day, k, spec)
        result = fills[k, spec]
        if result is None:
            continue
        tr, layers = result
        plan.append(tr)
        log[day.q.stamps[k]] = [*spec, layers, day.q.stamps[tr[4]]]
        if regular:
            break
    return tuple(plan), log


class Study:
    def __init__(self):
        self.refs = references()
        self.days = {}

    def __call__(self, day, base, distance):
        ctx = context(day, self.refs)
        if not ctx:
            return None
        rows = signals(day, ctx)
        full, reduced = dict(base=base), dict(base=limited(day, base))
        plans, fills, counts = {}, {}, Counter()
        for m, events in rows.items():
            full[m], normal = schedule(day, events, False, fills)
            reduced[m], guard = schedule(day, events, True, fills)
            plans[m] = dict(regular=normal, guard=guard)
            counts[m] = len(events)
        # Re-run through every planned entry close, excluding current OHLC.
        for k in {k for k, spec in fills}:
            test = signals(prefix(day, k), ctx)
            if any(test[m].get(k) != rows[m].get(k) for m in rows):
                print("Truncation mismatch", day.date, k)
                return None
        tight = {k: (label.replace("grid", "tight"), s, width)
                 for k, (label, s, width) in rows["grid"].items()}
        full["tight"], normal = schedule(day, tight, False, fills)
        reduced["tight"], guard = schedule(day, tight, True, fills)
        plans["tight"] = dict(regular=normal, guard=guard)
        for k, spec in fills:
            if spec[0].startswith("tight") and signals(prefix(day, k), ctx)["grid"].get(k) != rows["grid"][k]:
                return None
        self.days[day.date] = dict(plans=plans, previous=ctx[0], spacing=ctx[1][0][0])
        return full, dict.fromkeys(MODES, {}), reduced, {}, counts


def make(now, mode, cost, log):
    if mode in ("grid", "tight"):
        return GridBook(now, cost, log=log, tight=mode == "tight")
    return CachedBook(now, 20, cost, log=log)


def run():
    study = Study()
    name = replay((*PERIOD, 0), study="ea_models", modes=MODES, builder=study, book_factory=make)
    if name:
        return write(name+"_events", study.days)


if __name__ == "__main__":
    print(run())
