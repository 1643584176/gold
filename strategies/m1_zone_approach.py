"""Decide at the break using only the last uninterrupted path inside the frozen zone."""
from collections import Counter, defaultdict

from .m1_bollinger_replay import replay
from .m1_fixed_clock import read, write
from .m1_layer_ascent import routes
from .m1_market import prefix
from .m1_prior_excursion import NAME as PRIOR, review
from .m1_recent import PERIOD
from .m1_recent_quotes import sessions


LABEL = "zone_approach"
NAME = LABEL+"_recent_0_"
TYPES = ("cross", "weave", "edge")
CORE = ("first", "pullback", *TYPES, "avoid")
STAGES = (*CORE, *("fresh_"+m for m in CORE))
MODES = ("base", *(p+m+"_hold" for p in ("", "solo_") for m in STAGES))
CONTROLS = ("base", "first_hold", "pullback_hold", "solo_first_hold", "solo_pullback_hold")


def approach(day, k, lo, hi, side):
    """k is the pending entry open. Crossings include a final jump through the midpoint."""
    p = day.q.close
    if (k < 2 or k > len(p) or hi <= lo or side not in (-1, 1)
            or not (p[k-1] >= hi if side > 0 else p[k-1] < lo)):
        return None
    i = k-2
    while i >= 0 and day.times[i+1]-day.times[i] == 1 and lo <= p[i] < hi:
        i -= 1
    begin = i+1
    prices = p[begin:k-1]
    if not len(prices):
        return None
    halves = [side*(2*int(x)-lo-hi) for x in prices]
    turns = None
    if len(halves) == 1:
        state = "single"
    elif 0 in halves:
        state = "middle"
    elif max(halves) < 0:
        state = "jump"
    else:
        turns = sum((x > 0) != (y > 0) for x, y in zip(halves, halves[1:]+[1]))
        state = "edge" if turns == 0 else "cross" if turns == 1 else "weave"
    excess = side*(int(p[k-1])-(hi if side > 0 else lo-1))
    return dict(state=state, begin=begin, inside=len(prices), turns=turns,
                width=hi-lo, excess=excess)


def decisions(info, first, fresh, back=None):
    """An advance instruction is fixed at first. Waiting cannot create a second order."""
    state = info["state"]
    out = {"first": first}
    if state in TYPES:
        out[state] = first
    if state != "weave":
        out["avoid"] = first
    if back is not None:
        for mode in CORE:
            out.setdefault(mode, back)
    if fresh:
        out.update({"fresh_"+m: k for m, k in out.items()})
    return out


def path_result(day, row, width):
    """Descriptive only. Stop observing before a missing open or the liquidation open."""
    k, p = row["first"], day.q.close
    end = row.get("pullback", day.cutoff)
    for j in range(k, end-1):
        if day.times[j+1]-day.times[j] != 1:
            return "gap"
        if row["side"]*(int(p[j])-int(p[k-1])) >= width:
            return "advanced"
    return row["end"]


def classify(day, row, *, verify=False):
    k, side, b = row["first"], row["side"], row["band"]
    args = k, b["lower"], b["upper"], side
    info = approach(day, *args)
    if info is None:
        return None
    fresh = row["prior"] is None
    at = decisions(info, k, fresh, row.get("pullback"))
    if verify:
        view = approach(prefix(day, k), *args)
        if view != info or decisions(view, k, fresh) != {m: i for m, i in at.items() if i == k}:
            return None
    return dict(info, **at, fresh=fresh, side=side, band=b, end=row["end"],
                outcome=path_result(day, row, info["width"]),
                opens={m: day.q.stamps[i] for m, i in at.items()})


def orders(events):
    return {m: {r[m]: r["side"] for r in events.values() if m in r} for m in STAGES}


def matched(events, shift=0, types=TYPES):
    """Apply equal weights across the three paths within each shared geometry cell."""
    cells = defaultdict(lambda: defaultdict(Counter))
    for stamp, r in events.items():
        if r["state"] in types:
            cell = (stamp[:4], r["side"], r["fresh"], (r["width"]+shift)//50,
                    (r["excess"]+shift//2)//25)
            cells[cell][r["state"]][r["outcome"]] += 1
    result = {}
    for (year, _, fresh, *rest), by_state in cells.items():
        if len(by_state) != len(types):
            continue
        weight = min(sum(v.values()) for v in by_state.values())
        for key in ("all", year, "fresh" if fresh else "later"):
            group = result.setdefault(key, dict(weight=0, cells=0, totals={m: Counter() for m in types}))
            group["weight"] += weight
            group["cells"] += 1
            for m, outcomes in by_state.items():
                scale = weight/sum(outcomes.values())
                for label, n in outcomes.items():
                    group["totals"][m][label] += n*scale
    return result


def describe(days):
    events = {k: v for data in days.values() for k, v in data["events"].items()}
    return dict(counts=Counter(r["state"] for r in events.values()),
                fresh=Counter(r["state"] for r in events.values() if r["fresh"]),
                matched=matched(events), shifted=matched(events, 25),
                two_paths=matched(events, types=("cross", "weave")))


def collect(day, frozen, verify=False):
    events = {}
    for stamp, row in frozen.items():
        item = classify(day, row, verify=verify)
        if item is None or item["opens"]["first"] != stamp:
            return None
        events[stamp] = item
    return events


class Study:
    def __init__(self, days):
        self.days = days

    def __call__(self, day, base, distance):
        info = self.days[day.date]
        result = routes(day, base, orders(info["events"]), MODES)
        if result is None:
            return None
        info["plans"], schedules = result
        return schedules


def prepare():
    source = read(PRIOR+"events")
    days = {}
    for d, day in sessions().items():
        events = collect(day, source[d]["events"], verify=True)
        if events is None:
            return None
        days[d] = dict(events=events)
    return days


def run():
    days = prepare()
    if not days:
        return None
    profile = describe(days)
    write(NAME+"profile", profile)
    print(profile["counts"], profile["fresh"], flush=True)
    study = Study(days)
    if not replay((*PERIOD, 0), study=LABEL, modes=MODES, builder=study):
        return None
    for suffix in ("books", "windows", "trades", "summary"):
        previous = read(PRIOR+suffix)
        if any(previous[k] != v for k, v in read(NAME+suffix).items()
               if k.partition("-")[0] in CONTROLS):
            return None
    return review(study, NAME, MODES)


if __name__ == "__main__":
    print(run())
