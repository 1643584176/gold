"""Protect a post-entry concentration of executable closing prices, in cents per ounce."""
from bisect import bisect_left, bisect_right
from collections import Counter
from functools import partial

from .m1_accounts import limited
from .m1_bollinger_replay import COSTS, replay
from .m1_execution import cut, order, valid
from .m1_fixed_clock import read, write
from .m1_layer_departure import policy
from .m1_recent import PERIOD
from .m1_shift_timing import plan
from .m1_zone_approach import NAME as SOURCE


LABEL = "profit_zone"
NAME = LABEL+"_recent_0_"
ENTRIES = ("first", "weave")
RULES = ("hold", "fixed", "moving", "apart")
MODES = ("base", *(p+e+"_"+r for p in ("", "solo_") for e in ENTRIES for r in RULES))
CONTROLS = tuple(m for m in MODES if m == "base" or m.endswith("_hold"))


class Density:
    """Track the extreme left edges of all maximal integer intervals [x, x+width)."""

    def __init__(self, width):
        self.width = width
        self.prices = []
        self.count = 0
        self.left = self.right = None

    def add(self, value):
        # The maximum can only rise by one. Only sets containing the new tick can change it.
        p, w = self.prices, self.width
        pos = bisect_right(p, value)
        p.insert(pos, value)
        low = bisect_right(p, value-w, 0, pos)
        high = bisect_left(p, value+w, pos)
        for size in (self.count+1, self.count):
            start = max(low, pos-size+1)
            last = min(pos, high-size)
            while start <= last and p[start+size-1]-p[start] >= w:
                start += 1
            if start > last:
                continue
            while p[last+size-1]-p[last] >= w:
                last -= 1
            left, right = p[start+size-1]-w+1, p[last]
            if size > self.count:
                self.count, self.left, self.right = size, left, right
            else:
                self.left = min(left, self.left)
                self.right = max(right, self.right)
            break
        if self.count >= 2 and self.right < self.left+w:
            return self.left
        return None


def protect(marks, times, k, width, costs=COSTS):
    """Test the previous minute's boundary at each new close before updating it."""
    density = Density(width)
    live, done = {}, {}
    for offset, price in enumerate(marks):
        j = k+offset
        if times[j+1]-times[j] != 1:
            live.clear()
            density = Density(width)
            continue
        for key, (first, set_at, edge, moves) in live.items():
            if price < edge and key not in done:
                done[key] = dict(armed=first, set_at=set_at, boundary=edge, moves=moves,
                                 mark=price, at=j+1)
        if len(done) == 2*len(costs):
            break
        edge = density.add(price)
        if edge is None or edge <= 0 or price < edge:
            continue
        for c in costs:
            if edge <= c:
                continue
            for rule in ("fixed", "moving"):
                key = rule, c
                if key in done:
                    continue
                old = live.get(key)
                if old is None:
                    live[key] = (j, j, edge, 0)
                elif rule == "moving" and edge > old[2]:
                    live[key] = (old[0], j, edge, old[3]+1)
    return done


def signals(events):
    paths = {}
    for e in ENTRIES:
        source = {r[e]: (r["side"], r["band"]["width"]) for r in events.values() if e in r}
        for rule in RULES:
            paths[policy(e+"_"+rule)] = source
    return paths


def trigger_for(rule, width, cost, decisions):
    """The first fixed zone must clear the entire one-width break-even band.

    A rejected break never authorizes a later zone on this position.
    """
    if rule == "apart":
        fixed = decisions.get(("fixed", cost))
        return fixed if fixed and fixed["boundary"]-cost >= width else None
    return decisions.get((rule, cost))


class Routes:
    """Share one price scan across fees, overlays and independent books for each entry."""

    def __init__(self, costs=(0,)):
        self.costs = costs
        self.day = None
        self.cache = {}

    def begin(self, day):
        if self.day is not day:
            self.day = day
            self.cache = {}

    def execute(self, day, k, _, *, inputs, rule, cost):
        self.begin(day)
        side, width = inputs[k]
        key = k, side, width
        if key not in self.cache:
            tr = order(day, k, side)
            self.cache[key] = (tr, None)
        tr, decisions = self.cache[key]
        if not valid(tr):
            return None
        if rule == "hold":
            return tr
        if decisions is None:
            # The execution engine already includes spread, both slippages and commission.
            marks = (tr[7]//20).tolist()
            decisions = protect(marks, day.times, k, width, self.costs)
            self.cache[key] = tr, decisions
        trigger = trigger_for(rule, width, cost, decisions)
        return cut(tr, trigger["at"]) if trigger else tr

    def __call__(self, day, base, paths, modes):
        self.begin(day)
        full, reduced, details = dict(base=base), dict(base=limited(day, base)), {}
        for m in modes[1:]:
            inputs = paths[policy(m)]
            rule = m.rsplit("_", 1)[-1]
            costs = (0,) if rule == "hold" else self.costs
            for c in costs:
                fill = partial(self.execute, inputs=inputs, cost=c, rule=rule)
                route = plan(day, base, inputs, m.startswith("solo_"), fill=fill)
                if route is None:
                    return None
                key = (m, c) if c else m
                full[key], reduced[key], info = route
                if not c:
                    details[m] = info
        return details, (full, dict.fromkeys(modes, {}), reduced, {}, Counter())

    def evidence(self):
        return {self.day.q.stamps[k]: dict(side=side, width=w, end=tr[4],
                decisions={f"{rule}_{c}": row for (rule, c), row in results.items()})
                for (k, side, w), (tr, results) in self.cache.items() if results is not None}


class Study:
    def __init__(self):
        self.source = read(SOURCE+"events")
        self.routes = Routes(COSTS)
        self.days = {}

    def __call__(self, day, base, distance):
        events = self.source[day.date]["events"]
        result = self.routes(day, base, signals(events), MODES)
        if result is None:
            return None
        details, paths = result
        changes = {}
        for m in MODES[1:]:
            for c in COSTS[1:]:
                if (m, c) in paths[0]:
                    changes[f"{m}_{c}"] = [int([t[:6] for t in seq[m]] != [t[:6] for t in seq[m, c]])
                                            for seq in (paths[0], paths[2])]
        self.days[day.date] = dict(events=events, plans=details, protection=self.routes.evidence(),
                                   changes=changes)
        return paths


def run():
    study = Study()
    if not replay((*PERIOD, 0), study=LABEL, modes=MODES, builder=study):
        return None
    for suffix in ("books", "trades", "summary", "windows"):
        old = read(SOURCE+suffix)
        if any(v != old[k] for k, v in read(NAME+suffix).items() if k.partition("-")[0] in CONTROLS):
            return None
    return write(NAME+"events", study.days)


if __name__ == "__main__":
    print(run())
