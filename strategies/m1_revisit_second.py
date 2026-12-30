"""Exploratory account test after an unbroken first low (mirror for resistance)."""
import numpy as np

from .m1_clock_replay import PERIODS
from .m1_cost_turns import signals
from .m1_execution import annotated, cut, net, order, valid
from .m1_fixed_clock import read, write
from .m1_market import FILES, get_day, prefix
from .m1_revisit_probes import rebounds
from .m1_revisit_replay import replay
from .m1_revisit_review import review


def exit_bar(day, k, unit, end):
    """The first close one unit from the opening Bid schedules an exit in either direction."""
    hits = np.flatnonzero(np.abs(day.q.close[k:end]-int(day.q.op[k])) >= unit)
    return k+int(hits[0])+1 if hits.size else None


def candidate(day, line, row):
    k = row["bar"]+1
    view = prefix(day, k)
    pair = rebounds(view, line, signals(view))
    if (len(pair) != 2 or pair[1]["bar"] != k-1 or pair[1]["trough"] < pair[0]["trough"]
            or day.times[k] != day.times[k-1]+1 or k >= day.cutoff):
        return None
    side, unit = line["side"], line["scale"]
    held = order(day, k, side)
    if not valid(held):
        return dict(blocked=True, k=k, date=day.date)
    j = exit_bar(day, k, unit, held[4])
    if j is not None and exit_bar(prefix(day, j), k, unit, j) != j:
        return None
    guarded = held if j is None else cut(held, j)
    race = dict(back="same", further="opposite").get(row["outcome"], row["outcome"])
    return dict(date=day.date, k=k, entry=day.q.stamps[k], direction=side,
                source=row["event"], status="held", age=line["age"], race=race,
                early_exit=j is not None, hold=net(held), guard=net(guarded),
                orders=[list(x) for x in annotated(day, (held, guarded))])


def run():
    index = read("quote_index")
    if index["files"] != [[p.name, p.stat().st_size, p.stat().st_mtime_ns] for p in FILES]:
        return None
    modes = ("base", "guard")
    for period, _, start, end in PERIODS:
        original = read(f"revisit_{period}_events")
        sample = read(f"revisit_{period}_probes")
        daily = {d: dict(weekday=x["weekday"], events=[]) for d, x in original.items()}
        for r in sample["rows"]:
            if "held" not in r["groups"]:
                continue
            d = r["date"]
            line = original[d]["events"][r["event"]]
            event = candidate(get_day(d, index["days"]), line, r)
            if not event:
                return None
            daily[d]["events"].append(event)
        for day in daily.values():
            day["events"].sort(key=lambda r: r["k"])
        write(f"second_{period}_events", daily)
        if not replay(period, start, end, index["days"], study="second", modes=modes):
            return None
        if not review(period, study="second", modes=modes):
            return None
    return True


if __name__ == "__main__":
    print(run())
