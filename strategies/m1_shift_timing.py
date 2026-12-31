"""Enter when the local rebound first recovers, after progress, or on full resolution."""
from collections import Counter
from functools import partial

import numpy as np

from .m1_accounts import limited
from .m1_bollinger_replay import replay
from .m1_fixed_clock import read, write
from .m1_intraday_layers import SOURCE as FROZEN, attribution
from .m1_intraday_vacancy import priority
from .m1_intraday_wave import trailing
from .m1_layer_shift import NAME as SOURCE, context
from .m1_market import prefix
from .m1_recent import PERIOD
from .m1_recent_quotes import sessions
from .m1_shift_independent import NAME as SOLO, schedule


LABEL = "shift_timing"
NAME = LABEL+"_recent_0_"
RULES = ("directional", "early", "progress", "unambiguous")
MODES = ("base", *RULES, *("solo_"+m for m in RULES))
CONTROLS = {"base": (SOURCE, "base"), "directional": (SOURCE, "directional"),
            "solo_directional": (SOLO, "directional")}


def unanimous(row):
    """Even the rightmost lower band must have both edges below the leftmost upper band."""
    a, b = row["old_band"], row["new_band"]
    x, y = row["old_width"], row["new_width"]
    if row["shift"] == "down":
        a, b, x, y = b, a, y, x
    return a[1]-x < b[0] and a[1] < b[0]+y


def progress(day, k, side, floor, ceiling2, starts):
    """Stop at replacement, gap or an opposing resolution, including the signal minute."""
    c = day.q.close
    for j in range(k, min(day.cutoff-1, len(c))):
        if j in starts or day.times[j+1]-day.times[j] != 1:
            return None
        if (side < 0 and 2*int(c[j]) >= ceiling2) or (side > 0 and c[j] < floor):
            return None
        if side*(int(c[j])-int(c[k-1])) > 0:
            return j+1
    return None


def signals(day, frozen):
    result = context(day, [], frozen)
    if result is None:
        return None
    original, info = result
    starts = {row["j"] for row in frozen.values()}
    orders = {m: {} for m in RULES}
    records = {}
    for stamp, row in info["tests"].items():
        if row["shift"] not in ("up", "down"):
            continue
        k = row["k"]
        side = 1 if row["shift"] == "up" else -1
        # Only the two frozen zones and the recovery close are known at this open.
        orders["early"][k] = side
        if unanimous(row):
            orders["unambiguous"][k] = side
        args = k, side, row["floor"], row["ceiling2"]
        p = progress(day, *args, starts)
        if p is not None:
            if progress(prefix(day, p), *args, {j for j in starts if j < p}) != p:
                return None
            orders["progress"][p] = side
        # Subsequent outcomes label the observation and schedule the confirmed control only.
        outcome = row.get("first", row["end"])
        event = dict(k=k, side=side, clear=k in orders["unambiguous"],
                     progress=day.q.stamps[p] if p is not None else None,
                     floor=row["floor"], ceiling2=row["ceiling2"], status=outcome)
        if "first" in row:
            same = (outcome == "success") == (side == 1)
            event.update(status="agree" if same else "opposed", resolution=row["entry"])
            if same:
                orders["directional"][row["decision"]] = side
        records[stamp] = event
    if sorted(orders["directional"]) != original["directional"]:
        return None
    return orders, records


def enter(day, k, _, *, directions):
    return trailing(day, k, directions[k])


def plan(day, base, directions, independent, *, fill=None):
    times = sorted(directions)
    if fill is None:
        fill = partial(enter, directions=directions)
    if independent:
        full = schedule(day, times, (), fill=fill)
        reduced = schedule(day, times, (), regular=True, fill=fill)
        if full is None or reduced is None:
            return None
        details = dict(added=[day.q.stamps[t[0]] for t in full], postponed=[], lost=[])
    else:
        result = priority(day, base, times, True, extra_order=fill)
        if result is None:
            return None
        full, details = result
        reduced = limited(day, base)
    details["eligible"] = [day.q.stamps[k] for k in times]
    for label, seq in (("full", full), ("reduced", reduced)):
        if any(t[4] >= u[0] for t, u in zip(seq, seq[1:])):
            return None
        details[label] = {day.q.stamps[t[0]]: [*t[1:4], day.q.stamps[t[4]]] for t in seq}
    return full, reduced, details


class Timing:
    def __init__(self):
        self.source = read(FROZEN+"events")
        self.days = {}

    def __call__(self, day, base, distance):
        result = signals(day, self.source[day.date]["events"]["frozen"])
        if result is None:
            return None
        orders, events = result
        main, guards, plans = dict(base=base), dict(base=limited(day, base)), {}
        for m in MODES[1:]:
            route = plan(day, base, orders[m.removeprefix("solo_")], m.startswith("solo_"))
            if route is None:
                return None
            main[m], guards[m], plans[m] = route
        self.days[day.date] = dict(events=events, plans=plans)
        return main, dict.fromkeys(MODES, {}), guards, {}, Counter()


def worst_before(day, i, end, confirm, trade):
    """Estimated liquidation loss through the last full bar before the later fill."""
    q = day.q
    stop = min(end, confirm)
    side, price = trade["side"], trade["price"]
    marks = q.low[i:stop] if side > 0 else q.high[i:stop]+q.spread[i-1:stop-1]
    amounts = 20*(side*(marks-price)-30)
    # The exit bar's full range may occur after settlement. Use only the realized fill.
    worst = int(np.min(amounts, initial=0))
    if end < confirm:
        worst = min(worst, trade["pnl"])
    return -worst


def measures(days, records, actual, early, later):
    paired, breakdown, totals = {}, Counter(), Counter()
    for d, item in records.items():
        day = days[d]
        idx = {stamp: i for i, stamp in enumerate(day.q.stamps)}
        for stamp, row in item["events"].items():
            t = actual[early].get(stamp)
            if t is None:
                continue
            state = row["status"]
            breakdown[state] += 1
            totals[state] += t["pnl"]
            other = actual[later].get(row.get("resolution"))
            if state != "agree" or other is None:
                continue
            if other["side"] != row["side"] or t["side"] != row["side"]:
                return None
            j = idx[other["entry"]]
            paired[stamp] = dict(later=other["entry"], minutes=int(day.times[j]-day.times[row["k"]]),
                                 price_edge=row["side"]*(other["price"]-t["price"]),
                                 adverse=worst_before(day, row["k"], idx[t["exit"]], j, t),
                                 early_pnl=t["pnl"], later_pnl=other["pnl"],
                                 already_flat=t["exit"] < other["entry"])
    return dict(counts=breakdown, pnl=totals, paired=paired)


def coverage(records, logs, fills):
    """Attribute missed openings only after replay, including conflicts at an exit open."""
    counts = Counter()
    for date, data in records.items():
        day = [t for t in logs if t["entry"][:10] == date]
        for stamp in data["events"]:
            if stamp in fills:
                counts["filled"] += 1
                continue
            active = next((t for t in day if t["entry"] <= stamp <= t["exit"]), None)
            if active:
                counts["extra" if active["entry"] in fills else "original"] += 1
            else:
                counts["other"] += 1
    return counts


def checked(logs, records, mode):
    kept = {}
    if any(t["exit"] >= u["entry"] for t, u in zip(logs, logs[1:])):
        return None
    for t in logs:
        k = t["entry"]
        rule = records[k[:10]]["plans"][mode]
        if t["ounces"] == 1:
            if k not in rule["reduced"] or rule["reduced"][k][0] != t["side"]:
                return None
            continue
        if not any(k in p and [t["side"], t["price"], t["stop"]] == p[k][:3]
                   and t["exit"] <= p[k][3] for p in (rule["full"], rule["reduced"])):
            return None
        if mode.startswith("solo_") or k in rule["added"]:
            kept[k] = t
    return kept


def review(study):
    for suffix in ("trades", "books", "windows"):
        controls = {name: read(name+suffix) for name in (SOURCE, SOLO)}
        for key, value in read(NAME+suffix).items():
            mode, sep, rest = key.partition("-")
            if mode in CONTROLS:
                name, old = CONTROLS[mode]
                if controls[name][old+sep+rest] != value:
                    return None
    logs, days = read(NAME+"trades"), sessions()
    counts, actual, audit = Counter(), {}, {}
    for record in study.days.values():
        counts.update(v["status"] for v in record["events"].values())
    for m in MODES[1:]:
        held = checked(logs[m], study.days, m)
        if not held:
            return None
        actual[m] = held
        plans = [d["plans"][m] for d in study.days.values()]
        audit[m] = dict(eligible=sum(len(r["eligible"]) for r in plans),
                        planned=sum(len(r["added"]) for r in plans), actual=len(held))
        if not m.startswith("solo_"):
            audit[m]["effects"] = attribution(m, study.days, logs)
    details = {}
    for label in ("", "solo_"):
        report = measures(days, study.days, actual, label+"early", label+"directional")
        if report is None or sum(report["counts"].values()) != audit[label+"early"]["actual"]:
            return None
        details[label+"early"] = report
    write(NAME+"events", study.days)
    availability = coverage(study.days, logs["early"], actual["early"])
    if sum(availability.values()) != audit["early"]["eligible"]:
        return None
    write(NAME+"review", dict(outcomes=counts, results=details, coverage=availability))
    return write(NAME+"audit", audit)


def run():
    study = Timing()
    if replay((*PERIOD, 0), study=LABEL, modes=MODES, builder=study):
        return review(study)
    return None


if __name__ == "__main__":
    print(run())
