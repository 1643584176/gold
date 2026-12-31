"""Run every vectorbt passage variant on the unchanged 20-ounce serial accounts."""
from collections import Counter, deque
from itertools import product
from multiprocessing import Pool

import numpy as np

from .m1_accounts import limited
from .m1_bollinger_replay import replay
from .m1_execution import cut, order, valid
from .m1_fixed_clock import read, write
from .m1_market import FILES, get_day, prefix
from .m1_setup import span
from .m1_ten_year import PERIOD
from .m1_vbt_levels import signatures
from .m1_vbt_passage import (DIRECTIONS, DIVISORS, EXITS, GRID, INPUT, TIMINGS,
                             scale, triggers)


MODES = ("base", *(a+"_"+b for a, b in product(DIRECTIONS, EXITS)))
BATCHES = tuple(product(DIVISORS, TIMINGS))


def study(size, timing):
    return f"passage{size}_{timing}"


def retreat(prices, side, initial, step):
    """First completed close a full step off the best mark since entry."""
    marked = side*prices
    best = np.maximum(np.maximum.accumulate(marked), side*initial)
    hits = np.flatnonzero(best-marked >= step)
    return int(hits[0])+1 if hits.size else None


def execute(day, k, code, step):
    side = 1 if code > 0 else -1
    trade = order(day, k, side)
    if not valid(trade):
        # The opening quote has already crossed the proposed protective stop.
        return ()
    if abs(code) == 2:
        prices = day.q.close[k:trade[4]]
        i = retreat(prices, side, int(day.q.op[k]), step)
        if i is not None:
            if retreat(prefix(day, k+i).q.close[k:], side, int(day.q.op[k]), step) != i:
                return None
            trade = cut(trade, k+i)
    return trade


def schedules(day, items, step, rejected=None):
    """The reduced account starts flat at 06:00, even if a full plan was then busy."""
    paths, guards, cache = {}, {}, {}
    for col, mode in enumerate(MODES[1:]):
        plan, guard = [], ()
        for item in items:
            k, code = item[0], item[-1][col]
            opened = not plan or k > plan[-1][4]
            first_regular = not guard and day.times[k] >= 360
            if not (opened or first_regular):
                continue
            key = k, code
            if key not in cache:
                cache[key] = execute(day, k, code, step)
            tr = cache[key]
            if tr is None:
                return None
            if not tr:
                if rejected is not None:
                    rejected.add((day.q.stamps[k], 1 if code > 0 else -1))
                continue
            if opened:
                plan.append(tr)
            if first_regular:
                guard = (tr,)
        paths[mode], guards[mode] = tuple(plan), guard
    return paths, guards


def verify(day, previous, events, step, phase):
    """Independent passage counts, complete stream, parameter labels and signal prefixes."""
    prior = previous.q.close[:previous.cutoff]
    adjacent = np.diff(previous.times[:previous.cutoff]) == 1
    a, b = prior[:-1], prior[1:]
    generated = [e for e in triggers(day, step) if e[1] == phase]
    if len(generated) != len(events):
        return False
    for item, event in zip(events, generated, strict=True):
        k, _, side, pivot, confirmed, cross = event
        if (tuple(item[:6]) != event or day.times[k] != day.times[k-1]+1
                or not pivot < confirmed < cross <= k-1):
            return False
        view = prefix(day, k)
        if list(triggers(view, step))[-1:] != [event]:
            return False
        price = int(view.q.close[pivot])
        count = int(np.count_nonzero(adjacent & (((a < price) & (b > price))
                                                | ((a > price) & (b < price)))))
        policy = side if count <= 1 else -side
        codes = [direction*exit_ for direction in (side, -side, policy, -policy) for exit_ in (1, 2)]
        if item[6:] != [price, count, codes]:
            return False
    return True


class Plans:
    def __init__(self, size, timing, inputs):
        self.size, self.phase = size, TIMINGS.index(timing)
        self.inputs, self.audit = inputs, {}
        self.history = deque(maxlen=20)
        index = read("quote_index")["days"]
        for d in sorted(index):
            if PERIOD[1] <= d < PERIOD[2]:
                day = get_day(d, index)
                if day.cutoff:
                    self.previous = day
                    self.history.append(span(day))

    def __call__(self, day, base, distance):
        group = self.inputs[day.date][str(self.size)]
        step = group["step"]
        events = [item for item in group["items"] if item[1] == self.phase]
        if (step != scale(self.history, self.size)
                or not verify(day, self.previous, events, step, self.phase)):
            print("Event mismatch", day.date, self.size, self.phase, flush=True)
            return None
        self.previous = day
        self.history.append(span(day))
        rejected = set()
        result = schedules(day, events, step, rejected)
        if result is None:
            print("Order mismatch", day.date, self.size, self.phase, flush=True)
            return None
        paths, guards = result
        def descriptor(tr):
            return [day.q.stamps[tr[0]], tr[1], tr[3], day.q.stamps[tr[4]]]
        self.audit[day.date] = {m: [[descriptor(t) for t in seq], [descriptor(t) for t in guards[m]]]
                                for m, seq in paths.items()}
        paths["base"], guards["base"] = base, limited(day, base)
        return (paths, dict.fromkeys(MODES, {}), guards, {},
                Counter(events=len(events), empty_day=not events,
                        invalid_open_side=len(rejected)))


def check_fills(logs, audit):
    out = {}
    for mode in MODES[1:]:
        counts, grouped = Counter(), {}
        for t in logs[mode]:
            grouped.setdefault(t["entry"][:10], []).append(t)
        for d, fills in grouped.items():
            def matches(plan):
                if len(fills) > len(plan):
                    return False
                for t, (stamp, side, stop, end) in zip(fills, plan):
                    if t["entry"] != stamp or t["side"] != side:
                        return False
                    if t["ounces"] == 20 and (t["stop"] != stop or t["exit"] > end):
                        return False
                return True
            if not any(matches(plan) for plan in audit[d][mode]):
                print("Unexpected fill", d, mode)
                return None
            for t in fills:
                counts["micro" if t["ounces"] == 1 else "long" if t["side"] > 0 else "short"] += 1
        out[mode] = dict(counts, traded_days=len(grouped), empty_days=len(audit)-len(grouped))
    return out


def run(batch):
    size, timing = batch
    grid = read(INPUT)
    if (grid["files"] != signatures(FILES) or list(grid["days"]) != list(read("base_ten_plans"))
            or grid["params"] != [list(p) for p in GRID]):
        return None
    planner = Plans(size, timing, grid["days"])
    name = replay((*PERIOD, 0), study=study(size, timing), modes=MODES, builder=planner)
    if not name:
        return None
    counts = check_fills(read(name+"_trades"), planner.audit)
    if counts is None:
        return None
    write(name+"_actual", counts)
    return name


if __name__ == "__main__":
    with Pool(len(BATCHES)) as pool:
        print(pool.map(run, BATCHES))
