"""Wait for a pullback, another exit, or a break of the first excursion's extreme."""
from collections import Counter

from .m1_bollinger_replay import replay
from .m1_fixed_clock import read, write
from .m1_intraday_layers import attribution
from .m1_layer_ascent import compare, routes
from .m1_layer_departure import NAME as PRIOR, SOURCE, observe, policy
from .m1_market import prefix
from .m1_recent import PERIOD
from .m1_shift_timing import checked


LABEL = "excursion_state"
NAME = LABEL+"_recent_0_"
STAGES = ("first", "pullback", "second", "barrier", "phase", "race")
ONLY = {m: "leave" if m == "first" else "only_"+m for m in STAGES}
RULES = tuple(m+"_hold" for m in (*STAGES, *ONLY.values()))
MODES = ("base", *RULES, *("solo_"+m for m in RULES))


def trace(day, k, side, band, starts):
    """Entry indices point to the open after an observed close. Only closes set levels."""
    lo, hi = band["lower"], band["upper"]
    p = day.q.close
    initial = int(p[k-1])
    if not (initial >= hi if side > 0 else initial < lo):
        return None
    record = dict(first=k, first_side=side, initial=initial, band=band, trips=0, ties=0)
    far = initial
    outside = False
    for j in range(k, min(len(p), day.cutoff-1)):
        at = j+1
        if day.times[j]-day.times[j-1] != 1 or day.times[at]-day.times[j] != 1:
            return dict(record, end="gap", until=at)
        if at in starts:
            return dict(record, end="replaced", until=at)
        price = int(p[j])
        inside = lo <= price < hi
        if "pullback" not in record:
            if inside:
                advance = side*(far-initial)
                record.update(pullback=at, pullback_side=side, extreme=far,
                              advance=advance, extended=advance >= hi-lo)
                if "race" not in record:
                    record.update(race=at, race_side=side, trigger="return")
                if record["extended"]:
                    record.update(phase=at, phase_side=side)
            elif side*(price-far) > 0:
                far = price
                # A separate policy takes the first of progress or pullback, never both.
                if "race" not in record and side*(far-initial) >= hi-lo:
                    record.update(race=at, race_side=side, trigger="progress")
            continue
        if inside:
            if outside:
                record["trips"] += 1
            outside = False
            continue
        direction = 1 if price >= hi else -1
        if "second" not in record:
            record.update(second=at, second_side=direction)
        if direction != side or side*(price-far) > 0:
            record.update(barrier=at, barrier_side=direction)
            if not record["extended"]:
                record.update(phase=at, phase_side=direction)
            return dict(record, end="extended" if direction == side else "opposite", until=at)
        outside = True
        record["ties"] += int(price == far)
    return dict(record, end="cutoff" if day.cutoff < len(p) else "pending")


def verified(day, k, side, band, starts):
    row = trace(day, k, side, band, starts)
    if row is None:
        return None
    for at in sorted({row[x] for x in STAGES if x in row}):
        snap = trace(prefix(day, at), k, side, band, {i for i in starts if i <= at})
        if snap is None:
            return None
        for x in STAGES:
            if row.get(x, at+1) <= at:
                if snap.get(x) != row[x] or snap.get(x+"_side") != row[x+"_side"]:
                    return None
            elif x in snap:
                return None
        if "pullback" in snap:
            excursion = day.q.close[k-1:snap["pullback"]-1]
            extreme = int(excursion.max() if side > 0 else excursion.min())
            if extreme != row["extreme"] or any(snap[x] != row[x] for x in ("extreme", "extended")):
                return None
    return row


def signals(day, saved):
    previous = observe(day, saved)
    if previous is None:
        return None
    orders, events = previous
    starts = {r["k"] for r in events.values()}
    paths = {m: {} for m in ONLY.values()}
    observations = {}
    for stamp, event in events.items():
        if event["status"] not in ("forward", "opposed"):
            continue
        k = event["at"]
        row = verified(day, k, orders["leave"][k], event["band"], starts)
        if row is None:
            return None
        for stage, key in ONLY.items():
            if stage not in row:
                continue
            at = row[stage]
            if at in starts or at in paths[key]:
                return None
            paths[key][at] = row[stage+"_side"]
        observations[stamp] = row
    for stage, key in ONLY.items():
        paths[stage] = orders["live"] | paths[key]
    if paths["first"] != orders["first"] or paths["leave"] != orders["leave"]:
        return None
    return paths, observations


class Excursions:
    def __init__(self):
        self.source = read(SOURCE+"events")
        self.days = {}

    def __call__(self, day, base, distance):
        selected = signals(day, self.source[day.date]["events"])
        if selected is None:
            return None
        paths, observations = selected
        result = routes(day, base, paths, MODES)
        if result is None:
            return None
        plans, scheduled = result
        for row in observations.values():
            row["opens"] = {x: day.q.stamps[row[x]] for x in STAGES if x in row}
        self.days[day.date] = dict(events=observations, plans=plans)
        return scheduled


def links(days, logs, trades, initial, stage):
    """Attribute actual fills and compare only matched opens of the same observation."""
    records = {}
    for d, info in days.items():
        if not info["events"]:
            continue
        positions = [t for t in logs if t["entry"][:10] == d]
        for stamp, event in info["events"].items():
            at = event["opens"].get(stage)
            if at is None:
                continue
            matched = records[stamp] = dict(open=at)
            late = trades.get(at)
            if late is None:
                active = next((t for t in positions if t["entry"] <= at <= t["exit"]), None)
                if active is None:
                    matched["access"] = "flat_skipped"
                else:
                    matched["access"] = "extra" if active["entry"] in trades else "original_or_micro"
                continue
            matched.update(access="filled", pnl=late["pnl"])
            early = initial.get(event["opens"]["first"])
            if early is None:
                continue
            same = early["side"] == late["side"]
            matched.update(early_pnl=early["pnl"], same=same, delay=event[stage]-event["first"])
            if same:
                matched["price_cost"] = early["side"]*(late["price"]-early["price"])
    return records


def review(study):
    results = {}
    for suffix in ("trades", "books", "windows"):
        data = results[suffix] = read(NAME+suffix)
        reference = read(PRIOR+suffix)
        if any(reference[k] != v for k, v in data.items()
               if policy(k.partition("-")[0]) in ("base", "first", "leave")):
            return None
    logs = results["trades"]
    fills = {m: checked(logs[m], study.days, m) for m in MODES[1:]}
    if any(v is None or (m.startswith("solo_") and not v) for m, v in fills.items()):
        return None
    audit = {}
    for m, actual in fills.items():
        rule = policy(m)
        stage = next(s for s in STAGES if rule in (s, ONLY[s]))
        ref = m.replace(rule, "first" if rule in STAGES else "leave")
        paired = links(study.days, logs[m], actual, fills[ref], stage)
        change = compare(results["books"], results["windows"], ref, m)
        if change is None:
            return None
        row = audit[m] = dict(actual=len(actual), attempts=paired, vs_first=change,
                              eligible=sum(len(r["plans"][m]["eligible"]) for r in study.days.values()))
        if rule not in STAGES and len(actual) != sum(v["access"] == "filled" for v in paired.values()):
            return None
        if not m.startswith("solo_"):
            row["effects"] = attribution(m, study.days, logs)
    write(NAME+"events", study.days)
    write(NAME+"audit", audit)
    return Counter(r["end"] for x in study.days.values() for r in x["events"].values())


def run():
    study = Excursions()
    if replay((*PERIOD, 0), study=LABEL, modes=MODES, builder=study):
        return review(study)
    return None


if __name__ == "__main__":
    print(run())
