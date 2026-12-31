"""Post-replay sensitivity only. The realized fill list cannot choose future trades."""
from .m1_bollinger_replay import replay
from .m1_fixed_clock import read, write
from .m1_layer_ascent import routes
from .m1_layer_departure import NAME as PRIOR, SOURCE, observe
from .m1_recent import PERIOD
from .m1_shift_timing import checked


LABEL = "departure_dependency"
NAME = LABEL+"_recent_0_"
CONTROLS = ("base", "live_hold", "first_hold")


def masks(day, orders, filled):
    """Remove one eligible open or keep it as the sole addition to the outside events."""
    paths = dict(live=orders["live"], first=orders["first"])
    for i, stamp in enumerate(filled):
        drop, keep = dict(orders["first"]), dict(orders["live"])
        if stamp[:10] == day.date:
            if stamp not in day.q.stamps:
                return None
            k = day.q.stamps.index(stamp)
            if k not in orders["leave"] or k in keep:
                return None
            keep[k] = drop.pop(k)
        paths[f"drop{i}"], paths[f"keep{i}"] = drop, keep
    return paths


class Dependency:
    def __init__(self):
        attempts = read(PRIOR+"audit")["first_hold"]["attempts"]
        self.filled = sorted(v["entry"] for v in attempts.values() if v["access"] == "filled")
        self.modes = (*CONTROLS, *(f"{key}{i}_hold" for i in range(len(self.filled))
                                   for key in ("drop", "keep")))
        self.days = {}
        self.source = read(SOURCE+"events")

    def __call__(self, day, base, distance):
        seen = observe(day, self.source[day.date]["events"])
        if seen is None:
            return None
        selected = masks(day, seen[0], self.filled)
        if selected is None:
            return None
        result = routes(day, base, selected, self.modes)
        if result is None:
            return None
        plans, paths = result
        self.days[day.date] = dict(plans=plans)
        return paths


def run():
    study = Dependency()
    if not study.filled or not replay((*PERIOD, 0), study=LABEL, modes=study.modes, builder=study):
        return None
    for suffix in ("trades", "books", "windows"):
        ref = read(PRIOR+suffix)
        if any(ref[k] != v for k, v in read(NAME+suffix).items() if k.partition("-")[0] in CONTROLS):
            return None
    logs = read(NAME+"trades")
    books = read(NAME+"books")
    summary = read(NAME+"summary")
    audit = {}
    for i, stamp in enumerate(study.filled):
        case = audit[stamp] = {}
        for key in ("drop", "keep"):
            mode = f"{key}{i}_hold"
            actual = checked(logs[mode], study.days, mode)
            if actual is None or (key == "drop" and stamp in actual):
                return None
            ledger = books[mode+"-0-0"][0]
            case[key] = dict(mode=mode, included=stamp in actual,
                             passes=[v[0] for v in ledger if v[2] == "target_reached"],
                             net=summary[mode+"-0-0"]["net"])
    return write(NAME+"audit", audit)


if __name__ == "__main__":
    print(run())
