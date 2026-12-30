"""Separate motion of the quote, mean and band width, then reveal later closes."""
from collections import Counter, defaultdict

from .m1_bollinger import N
from .m1_bollinger_review import verify
from .m1_fixed_clock import read, write
from .m1_market import FILES, get_day
from .m1_outer_edge import branch
from .m1_outer_replay import STOP


ANCHORS = {f"2022-11-14T06:{m}:00+00:00" for m in ("06", "18", "20", "23")}
ANCHORS.add("2022-11-14T05:44:00+00:00")


def group(r):
    return "restored" if r["back"]["state"] == "restored" else "missed"


def match(rows, units):
    """Select different dates by already visible geometry and inventory, with no outcomes."""
    anchors = [a for a in rows if a["first"]["stamp"] in ANCHORS]
    result = []
    for a in anchors:
        date = a["first"]["stamp"][:10]
        for phase in ("first", "back", "second"):
            if phase not in a:
                continue
            choices = {}
            for b in rows:
                u, v = a["first"], b["first"]
                other = v["stamp"][:10]
                if (date == other or phase not in b or a["side"] != b["side"]
                        or u["position"] != v["position"]
                        or a[phase]["position"] != b[phase]["position"]):
                    continue
                if phase == "back" and b["route"] == "jump":
                    continue
                if phase == "second" and branch(a) != branch(b):
                    continue
                key = group(b) if phase == "back" else "closest"
                score = (abs(u["depth"]-v["depth"])+abs(u["half"]-v["half"])
                         +abs(units[date]-units[other]))
                pair = (score, abs(u["price"]-v["price"]), v["stamp"])
                if key not in choices or pair < choices[key]:
                    choices[key] = pair
            for kind, (score, difference, stamp) in choices.items():
                result.append(dict(anchor=a["first"]["stamp"], phase=phase, kind=kind,
                                   cents=score, price_gap=difference, other=stamp))
    return result


def collect(stats, r, future):
    a, s = r["first"], r["side"]
    stats["route"][r["route"]] += 1
    stats["first"][future["first"][0]] += 1
    if r["route"] in ("unreturned", "waiting"):
        stats[r["route"]][r["limit"]] += 1
    if r["route"] in ("unreturned", "jump"):
        return True
    b = r["back"]
    # Inward clearance = initial deficit + quote move + center drift + expansion.
    drift = b["mid_shift20"]/N+b["expansion"]
    if abs(-a["depth"]+b["move"]+drift-s*(b["price"]-b["edge"])) > 1e-6:
        return False
    state = b["state"]
    stats["return"][state] += 1
    stats["back_"+state][future["back"][0]] += 1
    stats["next_"+state][r["route"]] += 1
    stats["motion"]["more_band"] += int(drift > b["move"]+1e-8)
    stats["motion"]["widened"] += int(b["expansion"] > 0)
    stats["motion"]["instant_mid"] += int(r.get("middle") == b["i"])
    if r["route"] == "repeat":
        c = r["second"]
        status = "beyond" if c["vs_far"] < 0 else "tie" if c["vs_far"] == 0 else "held"
        stats["extreme"][status] += 1
        stats["second_"+status][future["second"][0]] += 1
        stats["repeat"]["positive_back"] += int(b["move"] > 0)
        stats["repeat"]["erased"] += int(b["move"] > 0 and c["vs_first"] <= 0)
        stats["repeat"]["strict_then_erased"] += int(state == "restored" and c["vs_first"] <= 0)
        stats["repeat"]["late_reclaim"] += int(state != "restored" and c["ever"])
        stats["signal_"+str(branch(r))][future["second"][0]] += 1
    return True


def costs(period, data):
    index = read("quote_index")
    if index["files"] != [[p.name, p.stat().st_size, p.stat().st_mtime_ns] for p in FILES]:
        return None
    logs = read(f"outer_{period}_{STOP}_trades")
    days, result = defaultdict(list), defaultdict(Counter)
    for m, trades in logs.items():
        for t in trades:
            if "event" in t:
                days[t["entry"][:10]].append((m, t))
    for d, records in days.items():
        day = get_day(d, index["days"])
        times = {s: i for i, s in enumerate(day.q.stamps)}
        setups = {r["first"]["stamp"]: r for r in data[d]}
        for m, t in records:
            r = setups[t["source"]]
            i, j = times[t["entry"]], times[t["exit"]]
            if (branch(r) != t["branch"] or i != r["second"]["i"]+1 or
                    t["side"] != (r["side"] if t["branch"] == "bounce" else -r["side"])):
                return None
            expense = verify(day, t, i, j, STOP, band_side=r["side"])
            if expense is None:
                print("Fill mismatch", m, t, flush=True)
                return None
            a = result[m]
            a["n"] += 1
            a["cost"] += expense
            a["net"] += t["pnl"]
            a["gross"] += t["pnl"]+expense
            a[t["event"]+"_net"] += t["pnl"]
            a["first_pair"] += int(r["rank"] == 1)
    return dict(result)


def review(period):
    data = read(f"outer_{period}_paths")
    units = {d: x["unit"] for d, x in read(f"base_{period}_scale").items()}
    pairs = match([r for day in data.values() for r in day], units)
    later = read(f"outer_{period}_outcomes")
    stats = {k: defaultdict(Counter) for k in ("all", "waves", "daily")}
    for d, rows in data.items():
        for i, (r, outcome) in enumerate(zip(rows, later[d], strict=True)):
            for k, keep in (("all", True), ("waves", r["rank"] == 1), ("daily", i == 0)):
                if keep and not collect(stats[k], r, outcome):
                    return None
    for key, values in stats.items():
        print(period, key, values["route"], values["return"], flush=True)
    audit = costs(period, data)
    if audit is None:
        return None
    return write(f"outer_{period}_comparison", dict(pairs=pairs, counts=stats, costs=audit))


if __name__ == "__main__":
    print(all(review(period) for period in ("early", "main")))
