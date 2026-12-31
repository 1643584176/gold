"""Freeze a price range from both legs of one swing. Compare immediate and delayed entries."""
from collections import Counter
from statistics import median

from .m1_accounts import limited
from .m1_bollinger_replay import CachedBook
from .m1_execution import cut
from .m1_fixed_clock import read, write
from .m1_intraday_position import CROSSES, NAME as CONTROL, context as position
from .m1_intraday_profile import Profile, run as replay
from .m1_intraday_vacancy import priority
from .m1_intraday_wave import trailing
from .m1_market import prefix
from .m1_recent_quotes import sessions
from .m1_window_ceiling import disjoint, rolling


LABEL = "intraday_overlap"
NAME = LABEL+"_recent_0_"
MODES = ("base", "all_day", "revisit", "step_step", "apart", "overlap",
         "touch", "resume", "escape", "either", "invalidate", "wick_resume", "wick_either")
WAITS = ("touch", "resume", "escape", "either", "wick_resume", "wick_either")


def shared(prices, row):
    """Extrema of strictly interior closes on each crossing, without the four endpoints."""
    down = prices[row["depart"]+1:row["touch"]]
    up = prices[row["back"]+1:row["reclaim"]]
    if not len(down) or not len(up):
        return None
    a, b = int(min(down)), int(max(down))
    c, d = int(min(up)), int(max(up))
    lo, hi = max(a, c), min(b, d)
    return dict(fall=[a, b], rise=[c, d], floor=lo, roof=hi,
                shape="apart" if lo > hi else "point" if lo == hi else "range")


def watch(day, row, band):
    """Wait until the prior swing ends, a gap, a failed test or a confirmed recovery."""
    q, t = day.q, day.times
    lo, hi = band["floor"], band["roof"]
    info = {}
    for i in range(row["j"]+1, min(day.cutoff, len(q.close))):
        if t[i]-t[i-1] != 1:
            return dict(info, status="gap", end=i)
        peak = bool(q.high[i] >= row["high"])
        bottom = bool(q.low[i] <= row["low"])
        if peak or bottom:
            # An M1 bar cannot establish the ordering of its high and low.
            tag = "both" if peak and bottom else "high" if peak else "low"
            coincident = bool(q.low[i] <= hi and q.high[i] >= lo)
            if (tag == "high" and "test" not in info and not coincident and q.close[i] > row["high"]
                    and i+1 < day.cutoff and t[i+1]-t[i] == 1):
                info["escape"] = info["either"] = i+1
            return dict(info, status=tag, end=i, same_bar=coincident)
        if "test" not in info:
            if q.low[i] > hi:
                continue
            if q.high[i] < lo:
                return dict(info, status="skipped", end=i)
            info["test"] = i
            info["test_close"] = int(q.close[i])
        if q.close[i] < lo:
            return dict(info, status="broken", end=i)
        if i+1 >= day.cutoff:
            return dict(info, status="cutoff", end=i)
        if t[i+1]-t[i] != 1:
            return dict(info, status="gap", end=i+1)
        if i == info["test"]:
            info["touch"] = i+1
        if q.close[i] > hi:
            return dict(info, status="resumed", end=i, resume=i+1, either=i+1)
    return dict(info, status="pending" if len(q.close) < day.cutoff else "cutoff")


def extremes(day, row):
    """First excursion above the density edge through the fall, then the trough before leaving."""
    q = day.q
    start = row["peak"]
    while start > 0 and q.close[start-1] > row["upper"]:
        start -= 1
    high = int(q.high[start:row["touch"]+1].max())
    low = int(q.low[row["peak"]:row["back"]+1].min())
    return dict(high=high, low=low)


def context(day, events):
    result = position(day, events)
    if result is None:
        return None
    old, records = result
    entries = {m: set(old.get(m, [])) for m in MODES[1:]}
    for row in records.values():
        if row["kind"] not in CROSSES:
            continue
        k = row["j"]+1
        band = shared(day.q.close, row)
        if band != shared(prefix(day, k).q.close, row):
            return None
        if band is None:
            if row["kind"] == "step_step":
                return None
            continue
        row["shared"] = band
        if band["shape"] == "apart":
            entries["apart"].add(k)
            continue
        entries["overlap"].add(k)
        limits = extremes(day, row)
        if (limits != extremes(prefix(day, k), row) or limits["high"] < row["high"]
                or limits["low"] > row["low"]):
            return None
        row["extremes"] = limits
        for tag, source in (("", row), ("wick_", dict(row, **limits))):
            study = watch(day, source, band)
            row[tag+"watch"] = study
            for field in ("touch", "resume", "escape", "either"):
                m = tag+field
                if m not in WAITS or field not in study:
                    continue
                due = study[field]
                if watch(prefix(day, due), source, band).get(field) != due:
                    return None
                entries[m].add(due)
                study[field+"_at"] = day.q.stamps[due]
    entries["invalidate"] = entries["overlap"]
    return {m: sorted(v) for m, v in entries.items()}, records


def first_breach(day, k, floor, end):
    for i in range(k, end):
        if day.q.close[i] < floor and day.times[i+1]-day.times[i] == 1:
            return i+1
    return None


class Overlap(Profile):
    def schedule(self, day, base, mode, times, info):
        if mode != "invalidate":
            return super().schedule(day, base, mode, times, info)
        verified = True

        def protected(current, k, side):
            nonlocal verified
            t = trailing(current, k, side)
            if t is None:
                return None
            floor = info[current.q.stamps[k]]["shared"]["floor"]
            end = first_breach(current, k, floor, t[4])
            if end is None:
                return t
            if first_breach(prefix(current, end), k, floor, end) != end:
                verified = False
            return cut(t, end)

        plan = priority(day, base, times, True, extra_order=protected)
        return plan if verified else None


def describe(rows):
    shapes, outcomes, contacts = Counter(), Counter(), Counter()
    sizes = []
    for r in rows:
        if r["kind"] not in CROSSES:
            continue
        if "shared" not in r:
            shapes["incomplete"] += 1
            continue
        band = r["shared"]
        shapes[band["shape"]] += 1
        if "watch" not in r:
            continue
        sizes.append(band["roof"]-band["floor"])
        w = r["watch"]
        stage = "tested_" if "test" in w else "untested_"
        outcomes[stage+w["status"]] += 1
        if w.get("same_bar"):
            contacts["coincident"] += 1
        if "test" in w:
            price = w["test_close"]
            contacts["below" if price < band["floor"] else "above" if price > band["roof"]
                     else "within"] += 1
    return dict(n=len(rows), shapes=shapes, outcomes=outcomes, contacts=contacts,
                median_width=median(sizes) if sizes else None)


def review():
    data, books, logs, windows = (read(NAME+s) for s in ("events", "books", "trades", "windows"))
    previous = read(CONTROL+"books")
    for m in ("revisit", "step_step"):
        if (logs[m] != read(CONTROL+"trades")[m] or windows[m] != read(CONTROL+"windows")[m]
                or any(v != previous[k] for k, v in books.items() if k.startswith(m+"-"))):
            return None
    days = [list(value["events"].values()) for value in data.values()]
    all_rows = [r for rows in days for r in rows]
    complete = [[r for r in rows if r["kind"] in CROSSES] for rows in days]
    common = [[r for r in rows if "watch" in r] for rows in days]
    groups = dict(all=describe(all_rows), first=describe([rows[0] for rows in days if rows]),
                  first_complete=describe([rows[0] for rows in complete if rows]),
                  first_overlap=describe([rows[0] for rows in common if rows]))
    actual = {}
    for m in ("overlap", *WAITS):
        added = {s for v in data.values() for s in v["plans"][m]["added"]}
        actual[m] = {t["entry"] for t in logs[m] if t["ounces"] == 20 and t["entry"] in added}
    comparisons = {}
    for m in WAITS:
        table = Counter()
        attribution = {}
        triggers = []
        for date, value in data.items():
            states = set()
            for key, r in value["events"].items():
                if "watch" not in r:
                    continue
                w = r["wick_watch" if m.startswith("wick_") else "watch"]
                due = w.get(m.removeprefix("wick_")+"_at")
                if due:
                    triggers.append(due)
                before, after = key in actual["overlap"], due in actual[m]
                state = "both" if before and after else "immediate" if before else "wait" if after else "neither"
                table[state] += 1
                if before and not after:
                    reason = "occupied_or_guarded" if due else w["status"]
                    table["miss_"+reason] += 1
                    states.add("miss_"+reason)
                elif before or after:
                    states.add(state)
            label = "+".join(sorted(states)) or "other"
            diff = books[m+"-0-0"][-1][date]-books["overlap-0-0"][-1][date]
            group = attribution.setdefault(label, dict(days=0, delta=0))
            group["days"] += 1
            group["delta"] += diff
        if set(triggers) != {s for v in data.values() for s in v["plans"][m]["eligible"]}:
            return None
        paired = {}
        for cost in (0, 20, 40):
            changes = []
            for i in range(14):
                left = books[f"overlap-{i}-{cost}"][-1]
                right = books[f"{m}-{i}-{cost}"][-1]
                if left.keys() != right.keys():
                    return None
                diff = [v-left[d] for d, v in right.items()]
                changes.append([sum(diff), sum(sorted(diff)[:-5])])
            paired[cost] = changes
        if sum(row["delta"] for row in attribution.values()) != paired[0][0][0]:
            return None
        comparisons[m] = dict(executed=table, merged=len(triggers)-len(set(triggers)),
                              day_groups=attribution, paired=paired)
    original = {t["entry"]: t for t in logs["overlap"] if t["entry"] in actual["overlap"]}
    additions = {s for v in data.values() for s in v["plans"]["invalidate"]["added"]}
    adjusted = {t["entry"]: t for t in logs["invalidate"] if t["entry"] in additions and t["ounces"] == 20}
    changed = []
    for k in sorted(original.keys() & adjusted.keys()):
        before, after = original[k], adjusted[k]
        if any(before[f] != after[f] for f in ("side", "price", "stop")):
            return None
        if (before["exit"], before["fill"]) != (after["exit"], after["fill"]):
            changed.append([k, before["exit"], after["exit"], after["pnl"]-before["pnl"]])
    exits = dict(changed=changed, added=sorted(adjusted.keys()-original.keys()),
                 missed=sorted(original.keys()-adjusted.keys()))
    return write(NAME+"review", dict(groups=groups, comparisons=comparisons, exits=exits))


def window_stress():
    """Reprice all complete starts, including the two additional qualifying February dates."""
    modes = ("base", "overlap", "resume", "wick_resume", "wick_either")
    days, source = sessions(), read("base_recent_plans")
    data, original = read(NAME+"events"), read(NAME+"windows")
    if not days or list(days) != list(data) or list(source) != list(data):
        return None

    def plans(day, base, _unused, choices):
        paths = dict(base=base)
        pos = {s: i for i, s in enumerate(day.q.stamps)}
        for m in choices[1:]:
            row = data[day.date]["plans"][m]
            plan = priority(day, base, [pos[s] for s in row["eligible"]], True)
            if plan is None or plan[1]["added"] != row["added"]:
                return None
            paths[m] = plan[0]
        return paths

    stress = {}
    for cost in (0, 20, 40):
        # rolling applies the fee once and supplies repriced base trades to the guard.
        windows = rolling(((d, source[date]) for date, d in days.items()), modes=modes, planner=plans,
                          cost=cost, book_factory=lambda start, mode: CachedBook(start, 20),
                          regular_plan=lambda day, base, choices, c: dict.fromkeys(choices, limited(day, base)))
        if not windows:
            return None
        stress[cost] = {}
        for m, rows in windows.items():
            if ([r[0] for r in rows] != [r[0] for r in original[m]] or
                    (not cost and [list(r) for r in rows] != original[m])):
                return None
            wins = [r for r in rows if r[2] == "target_reached"]
            stress[cost][m] = dict(windows=rows, passed=len(wins), disjoint=disjoint(wins))
    return write(NAME+"window_stress", stress)


def run():
    if replay(LABEL, MODES, context, planner=Overlap):
        if review():
            return window_stress()
    return None


if __name__ == "__main__":
    print(run())
