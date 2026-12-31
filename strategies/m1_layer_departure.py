"""First close outside a frozen intraday density range after a confirmed inner break."""
from collections import Counter

from .m1_bollinger_replay import replay
from .m1_fixed_clock import read, write
from .m1_intraday_layers import attribution
from .m1_layer_ascent import compare, routes
from .m1_layer_clearance import NAME as SOURCE, classify
from .m1_market import prefix
from .m1_recent import PERIOD
from .m1_shift_timing import checked


LABEL = "layer_departure"
NAME = LABEL+"_recent_0_"
COMBINED = ("live", "now", "same", "first")
ISOLATED = ("inside", "forward", "opposed", "leave")
POLICIES = (*COMBINED, *ISOLATED)
RULES = (*POLICIES, *(m+"_hold" for m in POLICIES))
MODES = ("base", *RULES, *("solo_"+m for m in RULES))


def departure(day, k, side, band, starts):
    """A new confirmation at the same close supersedes the older pending signal."""
    for j in range(k, min(len(day.q.close), day.cutoff-1)):
        if day.times[j]-day.times[j-1] != 1 or day.times[j+1]-day.times[j] != 1:
            return "gap", j+1
        if j+1 in starts:
            return "replaced", j+1
        price = int(day.q.close[j])
        if price < band["lower"] or price >= band["upper"]:
            actual = 1 if price >= band["upper"] else -1
            return ("forward" if side == actual else "opposed"), j+1
    return ("cutoff" if day.cutoff < len(day.q.close) else "pending"), None


def observe(day, events):
    """Rebuild each known confirmation before reading any departure prices."""
    signals = {}
    for stamp, sources in events.items():
        if len(sources) != 1:
            return None
        source, r = next(iter(sources.items()))
        k, side = r["k"], r["side"]
        if (not 0 < k < day.cutoff or stamp != day.q.stamps[k] or k in signals
                or day.times[k]-day.times[k-1] != 1
                or classify(prefix(day, k), r["armed"], k, side) != r):
            return None
        signals[k] = (source, side, r["live"], r["live_band"])
    return schedule(day, signals)


def schedule(day, signals):
    """Separate the inside trials from the existing outside orders before interleaving."""
    orders = {m: {} for m in POLICIES}
    records = {}
    starts = set(signals)
    for k in sorted(signals):
        source, side, location, band = signals[k]
        stamp = day.q.stamps[k]
        row = records[stamp] = dict(k=k, source=source, side=side, band=band, status=location)
        if location == "clear":
            orders["live"][k] = side
            continue
        if location == "missing":
            continue
        if location != "inside" or not band or not band["lower"] <= day.q.close[k-1] < band["upper"]:
            return None
        orders["inside"][k] = side
        result, at = departure(day, k, side, band, starts)
        row.update(status=result, at=at)
        if result in ("cutoff", "gap"):
            continue
        if at is None or departure(prefix(day, at), k, side, band,
                                   {i for i in starts if i <= at}) != (result, at):
            return None
        if result == "replaced":
            continue
        direction = side if result == "forward" else -side
        if at in starts or at in orders["leave"]:
            return None
        orders[result][at] = orders["leave"][at] = direction
        row.update(entry=day.q.stamps[at], delay=int(day.times[at]-day.times[k]),
                   exit_close=int(day.q.close[at-1]))
    for rule, inside in (("now", "inside"), ("same", "forward"), ("first", "leave")):
        if orders["live"].keys() & orders[inside].keys():
            return None
        orders[rule] = orders["live"] | orders[inside]
    return orders, records


class Departure:
    def __init__(self):
        self.source = read(SOURCE+"events")
        self.days = {}

    def __call__(self, day, base, distance):
        data = self.source[day.date]
        result = observe(day, data["events"])
        if result is None:
            return None
        orders, events = result
        planned = routes(day, base, orders, MODES)
        if planned is None:
            return None
        plans, paths = planned
        if plans["live"] != data["plans"]["live"]:
            return None
        self.days[day.date] = dict(events=events, plans=plans)
        return paths


def policy(mode):
    return mode.removeprefix("solo_").removesuffix("_hold")


def access(m, days, trades, fills, immediate):
    """Locate every inner attempt in the realized sequence, including exit opens."""
    rule = policy(m)
    result = {}
    for d, day in days.items():
        eligible = set(day["plans"][m]["eligible"])
        active = [t for t in trades if t["entry"][:10] == d]
        for start, row in day["events"].items():
            if row["status"] in ("clear", "missing"):
                continue
            stamp = start if rule in ("now", "inside") else row.get("entry")
            if stamp not in eligible:
                continue
            outcome = result[start] = dict(entry=stamp, status=row["status"])
            t = fills.get(stamp)
            if t is None:
                prior = next((x for x in active if x["entry"] <= stamp <= x["exit"]), None)
                if prior is None:
                    outcome["access"] = "flat_skipped"
                    before = [x for x in active if x["exit"] < stamp]
                    if before:
                        outcome["last_exit"] = before[-1]["exit"]
                        outcome["last_ounces"] = before[-1]["ounces"]
                        outcome["balance"] = before[-1]["balance"]
                else:
                    outcome["access"] = "extra" if prior["entry"] in fills else "original_or_micro"
                    outcome["occupied_by"] = prior["entry"]
                    side = -row["side"] if stamp != start and row["status"] == "opposed" else row["side"]
                    outcome["conflict"] = prior["side"] != side
                    outcome["held_at_trigger"] = prior["entry"] < start
                continue
            outcome.update(access="filled", pnl=t["pnl"])
            if stamp == start or start not in immediate:
                continue
            earlier = immediate[start]
            outcome.update(early_pnl=earlier["pnl"], delay=row["delay"])
            if t["side"] == earlier["side"]:
                # Positive means that entering later paid a worse price per ounce.
                outcome["price_cost"] = t["side"]*(t["price"]-earlier["price"])
    return result


def review(study):
    results = {}
    for suffix in ("trades", "books", "windows"):
        data = results[suffix] = read(NAME+suffix)
        ref = read(SOURCE+suffix)
        if any(ref[k] != v for k, v in data.items() if policy(k.partition("-")[0]) == "live"):
            return None
    logs = results["trades"]
    fills = {m: checked(logs[m], study.days, m) for m in MODES[1:]}
    if any(v is None or (m.startswith("solo_") and not v) for m, v in fills.items()):
        return None
    audit = {}
    for m, actual in fills.items():
        rule = policy(m)
        combined = rule in COMBINED
        immediate = m.replace(rule, "now" if combined else "inside")
        detail = access(m, study.days, logs[m], actual, fills[immediate])
        row = audit[m] = dict(actual=len(actual), attempts=detail,
                              eligible=sum(len(x["plans"][m]["eligible"]) for x in study.days.values()))
        if not m.startswith("solo_"):
            row["effects"] = attribution(m, study.days, logs)
        if combined:
            control = m.replace(rule, "live")
            row["vs_live"] = compare(results["books"], results["windows"], control, m)
            if row["vs_live"] is None:
                return None
        if rule != "live":
            outside = sum(len(x["plans"]["live"]["eligible"]) for x in study.days.values()) if combined else 0
            if len(detail)+outside != row["eligible"]:
                return None
    counts = Counter(r["status"] for d in study.days.values() for r in d["events"].values())
    write(NAME+"events", study.days)
    write(NAME+"audit", audit)
    return counts


def run():
    study = Departure()
    if replay((*PERIOD, 0), study=LABEL, modes=MODES, builder=study):
        return review(study)
    return None


if __name__ == "__main__":
    print(run())
