"""Test local recoveries while a larger decline remains unresolved. Prices are in cents."""
from collections import Counter
from datetime import datetime, timedelta

from .m1_fixed_clock import read, write
from .m1_intraday_density import zone
from .m1_intraday_descent import NAME as SOURCE, descent, reference_state
from .m1_intraday_profile import Profile, run as replay
from .m1_intraday_vacancy import priority
from .m1_intraday_wave import trailing
from .m1_market import prefix


LABEL = "intraday_layers"
NAME = LABEL+"_recent_0_"
CONTROLS = ("base", "all_day", "median", "held")
OPTIONS = ("latest", "clear", "wait", "inside", "release", "success", "failure", "race")
MODES = (*CONTROLS, *OPTIONS)


def layers(day, rows):
    """Consume frozen descents on their own close, with at most one active local test."""
    starts = {p["j"]: p for p in rows}
    candidates = {m: [] for m in OPTIONS}
    states, tests, pending = {}, {}, []
    current = watching = None
    end = min(day.cutoff-1, len(day.q.close))
    for j in range(end):
        k = j+1
        if day.times[k]-day.times[j] != 1:
            if watching is not None:
                watching.update(end="gap", until=j)
            current = watching = None
            pending.clear()
            continue
        if j in starts:
            # A newly identified return replaces the local test even on a break of its floor.
            if watching is not None:
                watching.update(end="replaced", until=j)
                watching = None
            current = starts[j]
            pending.append(current)
            continue
        if not pending and watching is None:
            continue
        price = int(day.q.close[j])
        if watching is not None:
            if 2*price >= watching["ceiling2"]:
                candidates["release"].append(k)
                candidates["wait"].append(k)
                if "first" not in watching:
                    watching.update(first="success", decision=k)
                    candidates["success"].append(k)
                    candidates["race"].append(k)
                watching.update(end="released", until=j)
                watching = None
            elif price < watching["floor"] and "first" not in watching:
                watching.update(first="failure", decision=k)
                candidates["failure"].append(k)
                candidates["race"].append(k)
        crossed = [p for p in pending if 2*price >= p["median2"]]
        if not crossed:
            continue
        if crossed[-1] is not current:
            states[k] = "older"
        else:
            candidates["latest"].append(k)
            older = [p for p in pending if p["high"] > current["high"]]
            largest = max(older, key=lambda p: p["median2"], default=None)
            if largest is None or 2*price >= largest["median2"]:
                states[k] = "single" if largest is None else "both"
                candidates["clear"].append(k)
                candidates["wait"].append(k)
            else:
                states[k] = "below_older"
                candidates["inside"].append(k)
                floor = int(day.q.close[current["j"]:j+1].min())
                watching = dict(local=current["j"], outer=largest["j"], ceiling2=largest["median2"],
                                local2=current["median2"], floor=floor, price=price)
                tests[k] = watching
        pending = [p for p in pending if p["median2"] > 2*price]
    if watching is not None:
        watching.update(end="cutoff" if day.cutoff < len(day.q.close) else "pending", until=end)
    return candidates, states, tests


def confirmed(day, observed):
    """Only copy levels reconstructible before the recovery. Ignore all saved outcomes."""
    rows = []
    for stamp, saved in observed.items():
        j = saved["j"]
        if stamp != day.q.stamps[j] or (rows and rows[-1]["j"] >= j):
            return None
        snap = prefix(day, j+1)
        z = zone(snap, j)
        frozen = descent(snap, j, z["lo"], z["hi"])
        if z["kind"] in ("gap", "tie", "sparse") or not frozen or any(
                saved.get(k) != v for k, v in frozen.items()):
            return None
        rows.append(frozen)
    return rows


def context(day, events, record):
    observed = record["events"]["frozen"]
    rows = confirmed(day, observed)
    if rows is None:
        return None
    choices, states, tests = layers(day, rows)
    if states != reference_state(day, observed.values()):
        return None
    for k in sorted(set(states).union(*choices.values())):
        sample = prefix(day, k)
        check, labels, watch = layers(sample, [r for r in rows if r["j"] < k])
        if (states.get(k) != labels.get(k) or
                any((k in check[m]) != (k in choices[m]) for m in OPTIONS)):
            return None
        for i, v in tests.items():
            if k == i or k == v.get("decision") or (v["end"] == "released" and k == v["until"]+1):
                if i not in watch or any(watch[i].get(a) != v[a] for a in (
                        "local", "outer", "ceiling2", "local2", "price", "floor")):
                    return None
                if k == v.get("decision") and watch[i].get("first") != v["first"]:
                    return None
    pos = {stamp: i for i, stamp in enumerate(day.q.stamps)}
    choices["all_day"] = [k for k, label, side in events if label == "expand" and side == 1]
    choices["median"] = sorted(states)
    choices["held"] = [pos[s] for s in record["plans"]["held"]["eligible"]]
    for mode in CONTROLS[1:]:
        if [day.q.stamps[k] for k in choices[mode]] != record["plans"][mode]["eligible"]:
            return None
    return choices, dict(states={day.q.stamps[k]: v for k, v in states.items()},
                         tests={day.q.stamps[k]: dict(v, k=k) for k, v in tests.items()})


class Layers(Profile):
    def __init__(self, signals, modes, select):
        records = read(SOURCE+"events")
        super().__init__(signals, modes, lambda day, events: select(day, events, records[day.date]))

    def schedule(self, day, base, mode, times, info):
        if mode not in ("failure", "race"):
            return super().schedule(day, base, mode, times, info)
        failures = {v["decision"] for v in info["tests"].values() if v.get("first") == "failure"}
        def fill(d, k, side):
            return trailing(d, k, -1 if k in failures else side)
        return priority(day, base, times, True, extra_order=fill)


def attribution(mode, days, logs):
    before = {t["entry"]: t for t in logs["base"] if t["ounces"] == 20}
    after = {t["entry"]: t for t in logs[mode] if t["ounces"] == 20}
    changes, extra, actual = [], [], {}
    for d, info in days.items():
        plan = info["plans"][mode]
        for stamp in plan["added"]:
            if stamp in after:
                extra.append(after[stamp]["pnl"])
                actual[stamp] = after[stamp]["pnl"]
        for stamp in plan["postponed"]:
            following = (datetime.fromisoformat(stamp)+timedelta(minutes=1)).isoformat()
            a, b = before.get(stamp), after.get(following)
            if a and b and all(a[k] == b[k] for k in ("side", "stop", "exit")):
                changes.append(b["pnl"]-a["pnl"])
    delta = sum(t["pnl"] for t in logs[mode])-sum(t["pnl"] for t in logs["base"])
    return dict(extra_net=sum(extra), actual=actual, matched=len(changes), delayed=sum(changes),
                other=delta-sum(changes)-sum(extra), delta=delta)


def zone_change(earlier, current):
    lower = current["lower"]-earlier["lower"]
    upper = current["upper"]-earlier["upper"]
    if lower == upper == 0:
        return "same"
    if lower*upper > 0:
        return "up" if lower > 0 else "down"
    return "narrower" if lower >= 0 and upper <= 0 else "wider"


def describe_tests(days, logs, filled):
    """Post-replay counts. No signal uses a future position or resolution."""
    source = read(SOURCE+"events")
    zones, breaks, positions = Counter(), Counter(), Counter()
    for d, report in days.items():
        rows = {r["j"]: r for r in source[d]["events"]["frozen"].values()}
        for v in report["events"]["tests"].values():
            shift = zone_change(rows[v["outer"]], rows[v["local"]])
            zones[shift] += 1
            if v.get("first") == "failure":
                breaks[shift] += 1
        for stamp in report["plans"]["failure"]["eligible"]:
            active = next((t for t in logs["base"] if t["entry"] < stamp < t["exit"]), None)
            if stamp in filled:
                positions["filled"] += 1
            elif active:
                positions["opposed" if active["side"] > 0 else "aligned"] += 1
            else:
                positions["other"] += 1
    return dict(zones=zones, breaks=breaks, positions=positions)


def review():
    days, books, logs, wins, audit = (read(NAME+k) for k in ("events", "books", "trades", "windows", "audit"))
    for suffix, data in (("books", books), ("trades", logs), ("windows", wins)):
        prior = read(SOURCE+suffix)
        if any(v != prior[k] for k, v in data.items() if k.split("-")[0] in CONTROLS):
            return None
    stats, endings, initial = Counter(), Counter(), Counter()
    for day in days.values():
        states, tests = day["events"]["states"], day["events"]["tests"]
        stats.update(states.values())
        for row in tests.values():
            endings[row["end"]] += 1
            initial[row.get("first", row["end"])] += 1
    previous = read(SOURCE+"review")["effects"]
    if stats != previous["eligible"] or sum(endings.values()) != stats["below_older"]:
        return None
    effects = {}
    for m in MODES[1:]:
        effect = attribution(m, days, logs)
        if len(effect["actual"]) != audit[m]["actual"]:
            return None
        effects[m] = effect
    filled = Counter(days[t[:10]]["events"]["states"][t] for t in effects["median"]["actual"])
    if filled != previous["filled"]:
        return None
    diagnostic = describe_tests(days, logs, effects["failure"]["actual"])
    if sum(diagnostic["zones"].values()) != stats["below_older"] or any(
            sum(diagnostic[k].values()) != initial["failure"] for k in ("breaks", "positions")):
        return None
    return write(NAME+"review", dict(states=stats, filled=filled, first=initial, endings=endings,
                                     effects=effects, diagnostic=diagnostic))


def run():
    if replay(LABEL, MODES, context, planner=Layers):
        return review()
    return None


if __name__ == "__main__":
    print(run())
