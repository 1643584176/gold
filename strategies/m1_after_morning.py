"""Compare the frozen first regular direction with the direction of a closed early trade."""
from collections import Counter, defaultdict, deque
from functools import partial

from .m1_accounts import limited
from .m1_baseline import adjust
from .m1_bollinger_replay import replay
from .m1_distribution_shift import flipped, regular_path
from .m1_execution import annotated, cut, net, order, rebuild, valid
from .m1_fixed_clock import read, write
from .m1_market import prefix
from .m1_ten_year import PERIOD


MODES = ("base", "scheduled", "stopped", "all", "wait", "flat")


def confirmation(day, start, side, level):
    """First eligible open after a close beyond the early signal in the new direction."""
    for i in range(start, day.cutoff):
        if day.times[i]-day.times[i-1] == 1 and side*(int(day.q.close[i-1])-level) > 0:
            return i
    return None


def settled(view, i, side):
    """Reconstruct the early exit using only quotes before the regular order."""
    cap = int(view.times.searchsorted(345))
    if not 0 < i < cap < len(view.q.close):
        return None
    early = order(view._replace(cutoff=cap), i, side)
    if not valid(early):
        return None
    if early[4] == cap:
        early = cut(early, cap)
        reason = "scheduled"
    else:
        reason = "stopped"
    return early[:6], reason, net(early)


def compare(day, base, delay):
    paths = dict.fromkeys(MODES, base)
    if day.times[base[0][0]] >= 360:
        return paths, {}
    early, first = base[:2]
    k, side = first[:2]
    if day.times[k] < 360 or day.times[k]-day.times[k-1] != 1 or early[4] >= k:
        return None
    closed = settled(prefix(day, k), early[0], early[1])
    if not closed or closed[0] != early[:6]:
        return None
    _, reason, pnl = closed
    level = int(day.q.close[early[0]-1])
    if side != early[1]:
        seq = flipped(day, base, 1, delay)
        if (not seq or seq[0] is not early or seq[1][:2] != (k, early[1])
                or not all(map(valid, seq))):
            return None
        paths[reason] = paths["all"] = seq
        paths["flat"] = (early,)
        at = confirmation(day, k, side, level)
        if at is None:
            paths["wait"] = (early,)
        elif confirmation(prefix(day, at), k, side, level) != at:
            return None
        elif at != k:
            fresh = regular_path(day, early, at, side, delay)
            if not fresh or fresh[1][:2] != (at, side) or not all(map(valid, fresh)):
                return None
            paths["wait"] = fresh
    note = dict(reason=reason, early=annotated(day, (early,))[0],
                group=reason if reason == "stopped" else "gain" if pnl > 0 else "loss" if pnl < 0 else "flat",
                signal=day.q.stamps[k-1], level=level, changed=side != early[1],
                wait=annotated(day, paths["wait"][1:]),
                base=annotated(day, base[1:]), carry=annotated(day, paths["all"][1:]))
    return paths, note


def plans(day, base, distance, *, source, history, events):
    delay = day.date >= "2023-01-01" and len(history) == 20 and sum(history) > max(0, max(history))
    result = compare(day, base, delay)
    if result is None:
        print("Early exit or replacement mismatch", day.date, flush=True)
        return None
    paths, note = result
    # Advance the frozen second-entry timing history only after today's decision.
    ref = source[day.date]
    raw = rebuild(day, ref["base"])
    if not raw or adjust(day, raw, history) != ref:
        print("Frozen timing mismatch", day.date, flush=True)
        return None
    counts = Counter()
    if note:
        events[day.date] = note
        counts[note["group"]] += 1
        counts["changed"] += int(note["changed"])
        if note["changed"]:
            wait = note["wait"]
            counts["absent" if not wait else
                   "immediate" if wait[0][0] == note["base"][0][0] else "later"] += 1
    # Defensive and micro days have no early order whose direction could be carried.
    return paths, {m: {} for m in MODES}, dict.fromkeys(MODES, limited(day, base)), {}, counts


def review(logs, events):
    """Match actual orders only if both books traded the early and regular signals."""
    dates = defaultdict(lambda: defaultdict(list))
    for mode, rows in logs.items():
        for trade in rows:
            if trade["ounces"] == 20:
                dates[trade["entry"][:10]][mode].append(trade)
    groups = defaultdict(Counter)
    for d, event in events.items():
        early = event["early"]
        group = groups[event["group"]]
        group["plans"] += 1
        group["conflicts"] += int(event["changed"])
        event["fills"] = {}
        for m in MODES:
            trades = dates[d][m]
            if not trades or trades[0]["entry"] != early[0]:
                if trades and trades[0]["side"] != event["base"][0][2]:
                    return None
                continue
            if len(trades) == 1:
                continue
            if (trades[0]["exit"], trades[0]["side"], trades[0]["pnl"]) != (early[1], early[2], early[3]):
                return None
            key = "carry" if m in (event["reason"], "all") else "base"
            if m == "flat" and event["changed"]:
                return None
            expected = event["wait" if m == "wait" else key]
            if len(trades)-1 > len(expected):
                return None
            for t, row in zip(trades[1:], expected):
                if (t["entry"], t["side"], t["stop"]) != (row[0], row[2], row[5]):
                    return None
            event["fills"][m] = [t["pnl"] for t in trades[1:]]
        if not event["changed"]:
            continue
        a, b = event["base"], event["carry"]
        group["paper_first"] += a[0][3]-b[0][3]
        group["paper_total"] += sum(r[3] for r in a)-sum(r[3] for r in b)
        fills = event["fills"]
        if "base" in fills and "all" in fills:
            group["paired"] += 1
            group["first_delta"] += fills["base"][0]-fills["all"][0]
            group["total_delta"] += sum(fills["base"])-sum(fills["all"])
    return groups


def run():
    source = read("base_ten_plans")
    events = {}
    builder = partial(plans, source=source, history=deque(maxlen=20), events=events)
    name = replay((*PERIOD, 0), study="after_morning", modes=MODES, builder=builder)
    if not name:
        return None
    groups = review(read(name+"_trades"), events)
    if groups is None:
        print("Realized direction mismatch")
        return None
    write(name+"_events", events)
    write(name+"_groups", groups)
    return name


if __name__ == "__main__":
    print(run())
