"""Test a completed departure's information at the next intraday range exit."""
from collections import Counter

from .m1_bollinger_replay import replay
from .m1_excursion_state import links
from .m1_fixed_clock import read, write
from .m1_intraday_density import densest
from .m1_intraday_layers import attribution, zone_change
from .m1_layer_ascent import compare, routes
from .m1_layer_departure import policy
from .m1_market import prefix
from .m1_recent import PERIOD
from .m1_shift_timing import checked
from .m1_two_directions import step


LABEL = "prior_excursion"
NAME = LABEL+"_recent_0_"
CORE = ("first", "pullback", "shift", "aligned")
STAGES = (*CORE, *("known_"+m for m in CORE), "select_first", "select_pullback")
MODES = ("base", *(p+m+"_hold" for p in ("", "solo_") for m in STAGES))


def band(prices, width):
    """Envelope of all mutually overlapping best intervals, no arbitrary tie winner."""
    if len(prices) < 2:
        return None
    count, spans = densest(prices, width)
    lo, last = spans[0][0], spans[-1][1]
    if count < 2 or last >= lo+width:
        return None
    return dict(lower=lo, upper=last+width, count=count, width=width)


def depart(day, start, j, prior):
    """The trial bar j supplies only the exit close. Even the scale predates it."""
    p = day.q.close
    if j < start+2:
        return None
    b = band(p[start:j], step(day, j-1))
    if not b or not b["lower"] <= p[j-1] < b["upper"] or b["lower"] <= p[j] < b["upper"]:
        return None
    side = 1 if p[j] >= b["upper"] else -1
    state = prior["result"] if prior else "fresh"
    same = prior["side"] == side if prior else None
    row = dict(first=j+1, side=side, initial=int(p[j]), band=b, start=start,
               prior=prior["first"] if prior else None, state=state, same=same)
    if state == "moved":
        row["shift"] = j+1
        if same:
            row["aligned"] = j+1
    return row


def complete(day, row, j):
    """Re-measure concentration at the first actual close back inside, at fixed scale."""
    p, b, side = day.q.close, row["band"], row["side"]
    if not b["lower"] <= p[j] < b["upper"]:
        return None
    outside = p[row["first"]-1:j]
    far = int(outside.max() if side > 0 else outside.min())
    advance = (far-row["initial"])*side
    updated = band(p[row["start"]:j+1], b["width"])
    change = zone_change(b, updated) if updated else "unresolved"
    result = "short"
    if advance >= b["upper"]-b["lower"]:
        if not updated:
            result = "unclear"
        else:
            result = "moved" if change == ("up" if side > 0 else "down") else "stayed"
    done = dict(row, pullback=j+1, end="return", far=far, advance=advance,
                result=result, updated=updated, change=change)
    for key in ("shift", "aligned"):
        done.setdefault(key, j+1)
    return done


def scan(day, verify=False):
    """One pending departure. A missing minute starts a new contiguous profile."""
    out = []
    start, current, prior = 0, None, None
    p = day.q.close
    for j in range(1, min(day.cutoff-1, len(p))):
        if day.times[j]-day.times[j-1] != 1 or day.times[j+1]-day.times[j] != 1:
            if current:
                out.append(dict(current, end="gap"))
            current = prior = None
            start = j+1 if day.times[j+1]-day.times[j] != 1 else j
            continue
        if current is None:
            current = depart(day, start, j, prior)
            if current and verify and depart(prefix(day, j+1), start, j, prior) != current:
                return None
        else:
            done = complete(day, current, j)
            if done:
                if verify and complete(prefix(day, j+1), current, j) != done:
                    return None
                out.append(done)
                prior, current = done, None
    if current:
        out.append(dict(current, end="pending" if day.cutoff > len(p) else "cutoff"))
    return out


def variants(row):
    """Separate an observed prior from the fallback, and isolate aligned switches."""
    result = dict(row)
    if row["prior"] is not None:
        result.update({"known_"+k: row[k] for k in CORE if k in row})
    if row["state"] == "moved" and row["same"]:
        result.update({"select_"+k: row[k] for k in ("first", "pullback") if k in row})
    return result


def paths(rows):
    return {m: {row[m]: row["side"] for row in rows if m in row} for m in STAGES}


class Study:
    def __init__(self):
        self.days = {}

    def __call__(self, day, base, distance):
        rows = scan(day, verify=True)
        if rows is None:
            return None
        rows = [variants(r) for r in rows]
        orders = paths(rows)
        result = routes(day, base, orders, MODES)
        if result is None:
            return None
        plans, schedules = result
        events = {}
        for row in rows:
            opens = {m: day.q.stamps[row[m]] for m in STAGES if m in row}
            events[opens["first"]] = dict(row, opens=opens)
        self.days[day.date] = dict(events=events, plans=plans)
        return schedules


def review(study, name=NAME, modes=MODES):
    logs, books, windows = (read(name+key) for key in ("trades", "books", "windows"))
    actual = {m: checked(logs[m], study.days, m) for m in modes[1:]}
    if not all(actual.values()):
        return None
    audit = {}
    for m, trades in actual.items():
        group = policy(m).rpartition("_")[0]
        first = ("solo_" if m.startswith("solo_") else "")+(group+"_" if group else "")+"first_hold"
        wait = first.replace("first", "pullback")
        tries = links(study.days, logs[m], trades, actual[first], policy(m))
        if len(trades) != sum(t["access"] == "filled" for t in tries.values()):
            return None
        row = audit[m] = dict(actual=len(trades), attempts=tries,
                              vs_first=compare(books, windows, first, m),
                              vs_wait=compare(books, windows, wait, m))
        if not row["vs_first"] or not row["vs_wait"]:
            return None
        if not m.startswith("solo_"):
            row["effects"] = attribution(m, study.days, logs)
    write(name+"events", study.days)
    write(name+"audit", audit)
    return Counter(r["state"] for d in study.days.values() for r in d["events"].values())


def run():
    study = Study()
    if replay((*PERIOD, 0), study=LABEL, modes=MODES, builder=study):
        return review(study)
    return None


if __name__ == "__main__":
    print(run())
