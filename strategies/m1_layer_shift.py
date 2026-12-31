"""Compare two frozen closing zones before a nested rebound resolves. UTC M1."""
from collections import Counter, defaultdict

import numpy as np

from .m1_fixed_clock import read, write
from .m1_intraday_density import densest
from .m1_intraday_layers import (NAME as PRIOR, SOURCE, attribution, confirmed, layers,
                                 zone_change)
from .m1_intraday_profile import Profile, run as replay
from .m1_intraday_vacancy import priority
from .m1_intraday_wave import trailing
from .m1_market import prefix
from .m1_two_directions import step


LABEL = "layer_shift"
NAME = LABEL+"_recent_0_"
CONTROLS = ("base", "all_day", "failure", "race")
OPTIONS = ("shift", "other", "directional", "equal_width", "new_closes")
MODES = (*CONTROLS, *OPTIONS)
ARM = ("local", "outer", "ceiling2", "local2", "floor", "price")


def region(day, first, stop, width):
    """Use the original width on either all preceding closes or newly observed ones."""
    prices = day.q.close[first:stop]
    if len(prices) < 2:
        return None
    count, spans = densest(prices, width)
    lower, last_edge = spans[0][0], spans[-1][1]
    if count < 2 or last_edge >= lower+width:
        return None
    last = first+min(int(np.flatnonzero((prices >= left) & (prices < left+width))[-1])
                     for left, _ in spans)
    if day.times[stop]-day.times[last] != stop-last:
        return None
    return dict(lower=lower, upper=last_edge+width)


def classify(outer, local):
    if local is None:
        return "missing"
    if (outer["lower"] == local["lower"]) != (outer["upper"] == local["upper"]):
        return "one_edge"
    return zone_change(outer, local)


def freeze_shift(day, outer, local):
    i, j = outer["j"], local["j"]
    w = step(day, i)
    same = region(day, 0, j, w)
    fresh = region(day, i, j, w)
    return dict(shift=classify(outer, local), equal_width=classify(outer, same),
                new_closes=classify(outer, fresh), old_width=w, new_width=step(day, j),
                old_band=[outer["lower"], outer["upper"]], new_band=[local["lower"], local["upper"]],
                equal_band=same, fresh_band=fresh)


def select(shift, outcome):
    """When the other boundary wins, discard the signal, never trade a later crossing."""
    if outcome not in ("failure", "success"):
        return []
    down = outcome == "failure"
    picks = ["shift" if (shift["shift"] == "down") == down else "other"]
    if shift["shift"] == ("down" if down else "up"):
        picks.append("directional")
    for m in ("equal_width", "new_closes"):
        if shift[m] != "missing" and (shift[m] == "down") == down:
            picks.append(m)
    return picks


def snapshot(day, rows, k):
    return layers(prefix(day, k), [r for r in rows if r["j"] < k])[2]


def context(day, events, frozen):
    rows = confirmed(day, frozen)
    if rows is None:
        return None
    at = {r["j"]: r for r in rows}
    paths, _, tests = layers(day, rows)
    times = {m: [] for m in OPTIONS}
    times["all_day"] = [k for k, label, side in events if label == "expand" and side == 1]
    times.update({m: paths[m] for m in ("failure", "race")})
    observations = {}
    for k, test in tests.items():
        # The first snapshot contains no outcome. Freeze the zone comparison here.
        armed = snapshot(day, rows, k).get(k)
        if not armed or "first" in armed or any(armed[a] != test[a] for a in ARM):
            return None
        old, new = at[armed["outer"]], at[armed["local"]]
        shift = freeze_shift(prefix(day, k), old, new)
        row = dict(shift, k=k, **test)
        result = test.get("first")
        if result:
            i = test["decision"]
            seen = snapshot(day, rows, i).get(k)
            if (not seen or seen.get("first") != result or seen.get("decision") != i
                    or any(seen[a] != armed[a] for a in ARM)
                    or freeze_shift(prefix(day, i), old, new) != shift):
                return None
            row["entry"] = day.q.stamps[i]
            row["selected"] = select(shift, result)
            for mode in row["selected"]:
                times[mode].append(i)
        observations[day.q.stamps[k]] = row
    if sorted(times["shift"]+times["other"]) != times["race"]:
        return None
    return times, dict(tests=observations, failures=paths["failure"])


class Shift(Profile):
    def __init__(self, signals, modes, selector):
        data = read(SOURCE+"events")
        super().__init__(signals, modes, lambda d, e: selector(d, e, data[d.date]["events"]["frozen"]))

    def schedule(self, day, base, mode, times, info):
        if mode == "all_day":
            return super().schedule(day, base, mode, times, info)
        failures = set(info["failures"])
        def fill(d, k, side):
            return trailing(d, k, -1 if k in failures else side)
        return priority(day, base, times, True, extra_order=fill)


def review():
    days, logs, audit = (read(NAME+s) for s in ("events", "trades", "audit"))
    for suffix in ("books", "trades", "windows"):
        before, after = read(PRIOR+suffix), read(NAME+suffix)
        if any(v != before[k] for k, v in after.items() if k.split("-")[0] in CONTROLS):
            return None
    previous = read(PRIOR+"events")
    counts = defaultdict(Counter)
    changes = Counter()
    effects = {}
    for m in MODES[1:]:
        effect = attribution(m, days, logs)
        if len(effect["actual"]) != audit[m]["actual"]:
            return None
        effects[m] = effect
    lost = Counter()
    for d, data in days.items():
        old = previous[d]["events"]["tests"]
        current = data["events"]["tests"]
        if old.keys() != current.keys():
            return None
        for stamp, v in current.items():
            if any(v[a] != val for a, val in old[stamp].items()):
                return None
            counts[v["shift"]][v.get("first", v["end"])] += 1
            changes["total"] += 1
            changes["width_changed"] += int(v["old_width"] != v["new_width"])
            for mode in ("equal_width", "new_closes"):
                if v[mode] == "missing":
                    changes[mode+"_missing"] += 1
                elif (v[mode] == "down") != (v["shift"] == "down"):
                    changes[mode+"_changed"] += 1
            if "shift" not in v.get("selected", ()):
                continue
            entry = v["entry"]
            if entry in effects["shift"]["actual"]:
                lost["filled"] += 1
            elif entry in data["plans"]["shift"]["added"]:
                lost["planned_only"] += 1
            elif any(t["entry"] <= entry <= t["exit"] for t in logs["shift"]):
                lost["occupied"] += 1
            else:
                lost["other"] += 1
    if sum(lost.values()) != audit["shift"]["eligible"]:
        return None
    return write(NAME+"review", dict(counts=counts, changes=changes, execution=lost, effects=effects))


def run():
    if replay(LABEL, MODES, context, planner=Shift):
        return review()
    return None


if __name__ == "__main__":
    print(run())
