"""Does physical separation of the two closing zones justify holding through a pullback?"""
from collections import Counter
from functools import partial

from .m1_accounts import limited
from .m1_bollinger_replay import replay
from .m1_execution import cut, order, valid
from .m1_fixed_clock import read, write
from .m1_intraday_layers import SOURCE as FROZEN, attribution
from .m1_intraday_vacancy import priority
from .m1_intraday_wave import trailing
from .m1_layer_shift import NAME as OVERLAY, context
from .m1_recent import PERIOD
from .m1_shift_independent import NAME as SOLO, schedule


LABEL = "shift_holding"
NAME = LABEL+"_recent_0_"
EXITS = ("trail", "hold", "apart", "overlap", "boundary")
MODES = ("base", *EXITS, *("solo_"+m for m in EXITS))
CONTROLS = {"base": (OVERLAY, "base"), "trail": (OVERLAY, "shift"),
            "solo_trail": (SOLO, "shift"), "solo_hold": (SOLO, "hold_shift")}


def apart(row):
    old, new = row["old_band"], row["new_band"]
    return max(old[0], new[0]) >= min(old[1], new[1])


def boundary(day, k, side, row):
    """Exit on the first opposite close of the same frozen pair, or the normal stop."""
    trade = order(day, k, side)
    if not valid(trade):
        return None
    for j in range(k, trade[4]):
        price = int(day.q.close[j])
        lost = price < row["floor"] if side == 1 else 2*price >= row["ceiling2"]
        if lost and day.times[j+1]-day.times[j] == 1:
            return cut(trade, j+1)
    return trade


def execute(day, k, _, *, signals, policy):
    row = signals[k]
    side = -1 if row["first"] == "failure" else 1
    if policy == "boundary":
        return boundary(day, k, side, row)
    if policy == "hold" or (policy == "apart" and apart(row)) or (
            policy == "overlap" and not apart(row)):
        trade = order(day, k, side)
        return trade if valid(trade) else None
    return trailing(day, k, side)


class Holding:
    def __init__(self):
        self.frozen = read(FROZEN+"events")
        self.source = read(OVERLAY+"events")
        self.days = {}

    def __call__(self, day, base, distance):
        result = context(day, [], self.frozen[day.date]["events"]["frozen"])
        if result is None:
            return None
        entries, info = result
        signals = {r["decision"]: {k: r[k] for k in ("old_band", "new_band", "floor", "ceiling2", "first")}
                   for r in info["tests"].values() if "shift" in r.get("selected", ())}
        times = entries["shift"]
        stamps = [day.q.stamps[k] for k in times]
        if sorted(signals) != times or stamps != self.source[day.date]["plans"]["shift"]["eligible"]:
            return None
        plans = {}
        self.days[day.date] = dict(plans=plans, apart=[day.q.stamps[k] for k in times if apart(signals[k])])
        main, guards = dict(base=base), dict(base=limited(day, base))
        for m in MODES[1:]:
            fill = partial(execute, signals=signals, policy=m.removeprefix("solo_"))
            if m.startswith("solo_"):
                for group in (main, guards):
                    group[m] = schedule(day, times, info["failures"], regular=group is guards, fill=fill)
                    if group[m] is None:
                        return None
                details = dict(added=[day.q.stamps[t[0]] for t in main[m]], postponed=[], lost=[])
            else:
                result = priority(day, base, times, True, extra_order=fill)
                if result is None:
                    return None
                main[m], details = result
                guards[m] = guards["base"]
            if any(t[4] >= u[0] for t, u in zip(main[m], main[m][1:])):
                return None
            for name, seq in (("full", main[m]), ("reduced", guards[m])):
                details[name] = {day.q.stamps[t[0]]: [*t[1:4], day.q.stamps[t[4]]] for t in seq}
            plans[m] = dict(details, eligible=stamps)
        return main, dict.fromkeys(MODES, {}), guards, {}, Counter()


def pairs(after, before):
    """Separate changes to exits of matched entries from entries freed or displaced."""
    a, b = [{t["entry"]: t for t in series} for series in (after, before)]
    common = a.keys() & b.keys()
    matched = sorted(k for k in common if all(a[k][f] == b[k][f] for f in ("price", "side", "stop", "ounces")))
    diffs = {k: a[k]["pnl"]-b[k]["pnl"] for k in matched
             if (a[k]["exit"], a[k]["fill"]) != (b[k]["exit"], b[k]["fill"])}
    delta = sum(t["pnl"] for t in after)-sum(t["pnl"] for t in before)
    return dict(common=len(matched), changed=diffs, gain=delta, unmatched=delta-sum(diffs.values()))


def occupancy(logs, mode, fills):
    """Use baseline occupancy only after replay. Never count an existing move twice."""
    standalone = logs["solo_"+mode]
    prior = {t["entry"]: t for t in logs["base"]}
    combined = {t["entry"]: t for t in logs[mode] if t["entry"] in fills}
    counts, meetings, together = Counter(), Counter(), {}
    for t in standalone:
        k = t["entry"]
        active = next((v for v in logs["base"] if v["entry"] <= k <= v["exit"]), None)
        if active is None:
            counts["vacant"] += 1
        else:
            counts["aligned" if active["side"] == t["side"] else "opposed"] += 1
        if k in combined:
            together[k] = combined[k]["pnl"]-t["pnl"]
    for t in combined.values():
        original = prior.get(t["exit"])
        if original:
            meetings["aligned" if t["side"] == original["side"] else "opposed"] += 1
    return dict(occupancy=counts, meetings=meetings, common=len(together),
                changed={k: v for k, v in together.items() if v})


def review(study):
    logs = read(NAME+"trades")
    for suffix in ("trades", "books", "windows"):
        source = {study_name: read(study_name+suffix) for study_name in (OVERLAY, SOLO)}
        for key, value in read(NAME+suffix).items():
            mode, sep, rest = key.partition("-")
            if mode in CONTROLS:
                name, ref = CONTROLS[mode]
                if source[name][ref+sep+rest] != value:
                    return None
    audit = {}
    for m in MODES[1:]:
        if any(t["exit"] >= u["entry"] for t, u in zip(logs[m], logs[m][1:])):
            return None
        for t in logs[m]:
            k = t["entry"]
            plan = study.days[k[:10]]["plans"][m]
            if t["ounces"] == 1:
                if k not in plan["reduced"] or plan["reduced"][k][0] != t["side"]:
                    return None
            elif not any(k in p and p[k][:3] == [t["side"], t["price"], t["stop"]]
                         and t["exit"] <= p[k][3] for p in (plan["full"], plan["reduced"])):
                return None
        if m.startswith("solo_"):
            fills = [t["entry"] for t in logs[m] if t["ounces"] == 20]
            ref = "solo_trail"
        else:
            fills = list(attribution(m, study.days, logs)["actual"])
            ref = "trail"
        if not fills:
            return None
        audit[m] = dict(actual=len(fills), apart=sum(k in study.days[k[:10]]["apart"] for k in fills),
                        eligible=sum(len(x["plans"][m]["eligible"]) for x in study.days.values()),
                        paired=pairs(logs[m], logs[ref]))
        if not m.startswith("solo_"):
            audit[m]["comparison"] = occupancy(logs, m, fills)
    write(NAME+"events", study.days)
    return write(NAME+"audit", audit)


def run():
    study = Holding()
    if replay((*PERIOD, 0), study=LABEL, modes=MODES, builder=study):
        return review(study)
    return None


if __name__ == "__main__":
    print(run())
