"""First regular trade at the original time. VectorBT levels, project fills and accounts."""
from collections import Counter, deque
from datetime import date

import numpy as np

from .m1_accounts import limited
from .m1_baseline import adjust
from .m1_bollinger_replay import replay
from .m1_distribution_shift import regular_path
from .m1_execution import annotated, rebuild, valid
from .m1_first_retry import trace
from .m1_fixed_clock import OUTPUT, read, write
from .m1_market import FILES, get_day, prefix
from .m1_setup import History
from .m1_ten_year import PERIOD
from .m1_vbt_levels import FEATURES, HIGHER, WINDOWS, signatures


MODES = ("base", "d1", "d3", "d5", "outer", "held", "back", "skip")
NAME = "vbt_levels_ten_0"


def classify(view, top, bottom):
    """Verify each feature using the actual closed-bar prefix, independent of VectorBT."""
    q = view.q
    if not bottom < q.op[0] < top:
        return 0, 0, "outside_open"
    if np.any(np.diff(view.times) != 1):
        return 0, 0, "gap"
    above, below = bool(np.any(q.close > top)), bool(np.any(q.close < bottom))
    if above == below:
        return 0, 0, "both" if above else "untouched"
    edge = 1 if above else -1
    side = int(np.sign(q.close[-1]-(top if above else bottom)))
    return edge, side, "touch" if not side else "held" if edge == side else "back"


def choose(states, original):
    """A repeated price counts once. The widest actually crossed range takes priority."""
    actions = dict.fromkeys(MODES, original)
    outer = None
    for n in WINDOWS:
        edge, side, state = states[n]
        if edge:
            outer = n
            actions[f"d{n}"] = side or original
    if outer is not None:
        _, side, state = states[outer]
        if side and side != original:
            actions["outer"] = actions[state] = side
            actions["skip"] = 0
    return actions, outer


def verify(day, k, features, ranges):
    view = prefix(day, k)._replace(times=day.times[:k+1])
    if (features["entry"] != day.q.stamps[k] or features["signal"] != view.q.stamps[-1]
            or features["close"] != view.q.close[-1] or len(ranges) != max(WINDOWS)
            or any(end and end > features["entry"] for end, _ in features["context"].values())):
        return None
    states = {}
    for n in WINDOWS:
        recent = list(ranges)[-n:]
        high, low = max(t[0] for t in recent), min(t[1] for t in recent)
        edge, side, state = classify(view, high, low)
        if features["levels"][str(n)] != [high, low, edge, side]:
            return None
        states[n] = edge, side, state
    return states


class Planner:
    def __init__(self, events):
        self.inputs = events
        self.source = read("base_ten_plans")
        self.history = History()
        self.ranges, self.delays = deque(maxlen=max(WINDOWS)), deque(maxlen=20)
        self.events = {}
        index = read("quote_index")["days"]
        for d in sorted(index):
            if PERIOD[1] <= d < PERIOD[2]:
                day = get_day(d, index)
                if day.cutoff:
                    self.advance(day)

    def advance(self, day):
        self.history.close(date.fromisoformat(day.date), day.q.op[0], day.q.close[-1])
        self.ranges.append((int(day.q.high[:day.cutoff].max()), int(day.q.low[:day.cutoff].min())))

    def __call__(self, day, base, distance):
        paths, counts = dict.fromkeys(MODES, base), Counter()
        row = self.source[day.date]
        raw = rebuild(day, row["base"])
        if not raw:
            return None
        k, side = base[0][:2]
        if day.times[k] >= 360:
            feature = self.inputs.get(day.date)
            states = verify(day, k, feature, self.ranges) if feature else None
            if not states:
                print("Level mismatch", day.date, flush=True)
                return None
            actions, outer = choose(states, side)
            reverse = None
            if -side in actions.values():
                delay = (day.date >= "2023-01-01" and len(self.delays) == 20
                         and sum(self.delays) > max(0, max(self.delays)))
                reverse = regular_path(day, None, k, -side, delay)
                if (not reverse or reverse[0][:2] != (k, -side) or not all(map(valid, reverse))
                        or any(a[4] >= b[0] for a, b in zip(reverse, reverse[1:]))):
                    print("Regular sequence mismatch", day.date, flush=True)
                    return None
            for mode, new in actions.items():
                if new != side:
                    paths[mode] = reverse if new else ()
                    counts[mode] += 1
            # A displaced later instruction is reconstructed for attribution only.
            route = trace(day, self.history, raw[0], base[0])
            if not route:
                print("Route mismatch", day.date, flush=True)
                return None
            self.events[day.date] = dict(route=route, states=states, outer=outer, actions=actions,
                                         base=annotated(day, base), reverse=annotated(day, reverse or ()))
        if adjust(day, raw, self.delays) != row:
            return None
        self.advance(day)
        primary = {m: limited(day, seq) if seq else () for m, seq in paths.items()}
        return paths, {m: {} for m in MODES}, primary, {}, counts


def check_fills(logs, events):
    counts = {m: Counter() for m in logs}
    for mode, log in logs.items():
        for trade in log:
            item = events.get(trade["entry"][:10])
            if not item:
                continue
            side = item["actions"][mode]
            if not side:
                return None
            fills = item.setdefault("fills", {}).setdefault(mode, [])
            swapped = side != item["actions"]["base"]
            plan = item["reverse" if swapped else "base"]
            if len(fills) >= len(plan):
                return None
            row = plan[len(fills)]
            if (trade["entry"] != row[0] or trade["side"] != row[2]
                    or (trade["ounces"] == 20 and trade["stop"] != row[5])):
                return None
            if not fills and swapped:
                counts[mode]["micro" if trade["ounces"] == 1 else "regular"] += 1
            fills.append([trade["ounces"], trade["pnl"]])
    return counts


def run():
    data = read(FEATURES)
    if data["files"] != signatures([*FILES, *HIGHER.values(), OUTPUT/"base_ten_plans.json"]):
        print("Regenerate UTC features")
        return None
    planner = Planner(data["events"])
    name = replay((*PERIOD, 0), study="vbt_levels", modes=MODES, builder=planner)
    if not name or name != NAME or planner.events.keys() != planner.inputs.keys():
        return None
    counts = check_fills(read(name+"_trades"), planner.events)
    if counts is None:
        print("Unmatched execution")
        return None
    write(name+"_events", planner.events)
    write(name+"_actual", counts)
    return name


if __name__ == "__main__":
    print(run())
