"""At the first confirmed break, check the whole day or only the intervening closes."""
from collections import Counter

from .m1_bollinger_replay import replay
from .m1_fixed_clock import read, write
from .m1_intraday_layers import attribution
from .m1_layer_ascent import NAME as SOURCE, TIMING, compare, routes
from .m1_layer_shift import region
from .m1_market import prefix
from .m1_recent import PERIOD
from .m1_shift_holding import occupancy
from .m1_shift_timing import checked
from .m1_two_directions import step


LABEL = "layer_clearance"
NAME = LABEL+"_recent_0_"
RULES = ("both", "live", "wait", "both_hold", "live_hold", "wait_hold")
MODES = ("base", *RULES, *("solo_"+m for m in RULES))


def location(price, side, band):
    if band is None:
        return "missing"
    if band["lower"] <= price < band["upper"]:
        return "inside"
    return "clear" if (price >= band["upper"]) == (side > 0) else "opposed"


def classify(day, armed, k, side):
    """The confirmation close sets the scale and location but cannot vote in the range."""
    j = k-1
    if not 0 < armed < k < day.cutoff or day.times[k]-day.times[armed-1] != k-armed+1:
        return None
    width = step(day, j)
    price = int(day.q.close[j])
    info = dict(armed=armed, k=k, side=side, width=width, close=price)
    for key, start in (("live", 0), ("wait", armed-1)):
        band = region(day, start, j, width)
        info[key+"_band"] = band
        info[key] = location(price, side, band)
    return info


def select(day, old, new):
    """Use only the arming and resolution moments in the audited event logs."""
    pos = {s: k for k, s in enumerate(day.q.stamps)}
    candidates = {}
    for source, rows in (("prior", old), ("rise", new["events"]["tests"])):
        for stamp, r in rows.items():
            if r["status"] != "agree":
                continue
            if source == "prior":
                entry, side = r["resolution"], r["side"]
            else:
                entry, side = r["entry"], 1 if r["shift"] == "up" else -1
            if entry not in pos or pos.get(stamp) != r["k"]:
                return None
            candidates.setdefault(entry, []).append((source, r["k"], side))
    orders = {key: {} for key in ("both", "live", "wait")}
    events = {}
    for entry in sorted(candidates):
        inputs = candidates[entry]
        if len({x[2] for x in inputs}) != 1:
            continue
        k = pos[entry]
        orders["both"][k] = inputs[0][2]
        for source, armed, side in inputs:
            event = classify(day, armed, k, side)
            if event is None or classify(prefix(day, k), armed, k, side) != event:
                return None
            events.setdefault(entry, {})[source] = event
            for key in ("live", "wait"):
                if event[key] == "clear":
                    orders[key][k] = side
    if list(events) != new["plans"]["both"]["eligible"]:
        return None
    return orders, events


class Clearance:
    def __init__(self):
        self.old = read(TIMING+"events")
        self.new = read(SOURCE+"events")
        self.days = {}

    def __call__(self, day, base, distance):
        selected = select(day, self.old[day.date]["events"], self.new[day.date])
        if selected is None:
            return None
        orders, events = selected
        result = routes(day, base, orders, MODES)
        if result is None:
            return None
        plans, paths = result
        self.days[day.date] = dict(events=events, plans=plans)
        return paths


def review(study):
    results = {}
    for suffix in ("trades", "books", "windows"):
        data = results[suffix] = read(NAME+suffix)
        ref = read(SOURCE+suffix)
        if any(ref[key] != v for key, v in data.items()
               if key.partition("-")[0].removeprefix("solo_") in ("both", "both_hold")):
            return None
    logs = results["trades"]
    audit = {}
    for m in MODES[1:]:
        fills = checked(logs[m], study.days, m)
        if not fills:
            return None
        row = audit[m] = dict(actual=len(fills),
                              eligible=sum(len(v["plans"][m]["eligible"]) for v in study.days.values()))
        if not m.startswith("solo_"):
            row["effects"] = attribution(m, study.days, logs)
            row["comparison"] = occupancy(logs, m, fills)
        rule = m.removeprefix("solo_").removesuffix("_hold")
        if rule == "both":
            continue
        control = m.replace(rule, "both")
        row["vs_both"] = compare(results["books"], results["windows"], control, m)
        if row["vs_both"] is None:
            return None
        row["locations"] = Counter(info[rule] for day in study.days.values()
                                   for event in day["events"].values() for info in event.values())
    write(NAME+"events", study.days)
    return write(NAME+"audit", audit)


def run():
    study = Clearance()
    if replay((*PERIOD, 0), study=LABEL, modes=MODES, builder=study):
        return review(study)
    return None


if __name__ == "__main__":
    print(run())
