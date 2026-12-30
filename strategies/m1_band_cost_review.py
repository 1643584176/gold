"""Verify shadow cost states, match contemporaneous paths and audit every new fill."""
from collections import Counter, defaultdict
from multiprocessing import Pool

import numpy as np

from .m1_band_cost import STOP, choice, endpoint, trace
from .m1_bollinger import fixed
from .m1_bollinger_review import verify
from .m1_clock_replay import PERIODS
from .m1_execution import cut, net
from .m1_fixed_clock import read, write
from .m1_market import FILES, get_day, prefix
from .m1_outer_edge import equal, observe
from .m1_outer_review import ANCHORS


def check(day, row, lot, last):
    """Rebuild eligibility with regular execution marks and market orders."""
    k, s = row["first"]["i"]+1, row["side"]
    if last < k:
        return lot == dict(status="no_open")
    if day.times[last]-day.times[k-1] != last-k+1:
        return False
    tr = fixed(day, k, s, STOP)
    if tr is None:
        return lot == dict(status="invalid")
    if (lot["entry"], lot["stop"]) != tr[2:4]:
        return False
    end = min(last+1, tr[4])
    if tr[4] <= last:
        if lot.get("hit") != end or lot["hit_net"] != net(tr) or "net" in lot:
            return False
    elif lot.get("net") != tr[7][last-k] or "hit" in lot:
        return False
    marks = tr[7][:end-k]
    if marks.size and (lot["best"] != marks.max() or lot["best_i"] != k+marks.argmax()):
        return False
    exits = np.flatnonzero(marks >= 0)+k
    if not exits.size:
        return not any(key in lot for key in ("quoted", "trial", "paid"))
    if lot.get("quoted") != exits[0] or lot["quoted_net"] != tr[7][exits[0]-k]:
        return False
    attempts = [int(x)+1 for x in exits if x < last]
    if not attempts:
        return "trial" not in lot and "paid" not in lot
    first = attempts[0]
    if lot.get("trial") != first or lot["trial_net"] != net(cut(tr, first)):
        return False
    for j in attempts:
        value = net(cut(tr, j))
        if value >= 0:
            return lot.get("paid") == j and lot.get("paid_net") == value
    return "paid" not in lot


def matched(row, phase, units):
    """Compare same side, initial and current book, bounce and observable geometry."""
    a, b, v = row["first"], row["back"], row[phase]
    key = row["side"], a["position"], v["position"], b["state"] == "restored"
    shape = (a["depth"], a["half"], units[a["stamp"][:10]], b["move"], b["bounce"])
    if phase == "second":
        shape += (v["vs_first"],)
    return key, shape


def nearest(rows, phase, units):
    anchors = [r for r, _ in rows if r["first"]["stamp"] in ANCHORS]
    result = []
    for a in anchors:
        key, start = matched(a, phase, units)
        stamp = a["first"]["stamp"]
        best = {}
        for r, group in rows:
            other = r["first"]["stamp"]
            if stamp[:10] == other[:10]:
                continue
            conditions, shape = matched(r, phase, units)
            if key != conditions:
                continue
            score = sum(abs(x-y) for x, y in zip(start, shape))
            pair = score, abs(a["first"]["price"]-r["first"]["price"]), other
            if group not in best or pair < best[group]:
                best[group] = pair
        for group, (score, difference, other) in best.items():
            result.append(dict(anchor=stamp, phase=phase, group=group,
                               distance=score, price_gap=difference, other=other))
    return result


def collect(stats, row, lot, back, future):
    stats["all"][lot["status"]] += 1
    stats["route"][row["route"]] += 1
    if row["route"] in ("unreturned", "waiting"):
        stats["censored"][row["limit"]] += 1
    if back is not None:
        restored = row["back"]["state"] == "restored"
        key = "back_restored" if restored else "back_missed"
        state = ("stop" if "hit" in back else "below" if back["net"] < 0 else "covered")
        stats[key][state] += 1
        stats[key+"_path"][back["status"]] += 1
        stats[key+"_"+state][future["back"][0]] += 1
    if row["route"] != "repeat":
        return
    status = lot["status"]
    stats["second"][status] += 1
    stats["second_"+status][future["second"][0]] += 1
    if row["back"]["state"] == "restored":
        stats["restored_second"][status] += 1
    if "hit" in lot:
        hit = lot["hit"]
        stats["stops"]["by_back" if hit <= row["back"]["i"] else
                       "between" if hit < endpoint(row) else "same_bar"] += 1
    if "trial" in lot:
        stats["trial"]["covered" if lot["trial_net"] >= 0 else "failed"] += 1
        if lot["trial_net"] < 0 and "paid" in lot:
            stats["trial"]["later_paid"] += 1
    elif "quoted" in lot:
        stats["trial"]["at_second_only"] += 1
    which = choice(row, lot)
    if which:
        stats["selected"][which] += 1
        stats["path_"+which][future["second"][0]] += 1
        stats["from_"+which][status] += 1

def wave(day, rows, stats):
    """Follow each initial lot through the entire wave, including repeat crossings."""
    by_start = {r["first"]["i"]: r for r in rows}
    result = []
    for row in rows:
        if row["rank"] != 1 or row["route"] != "repeat":
            continue
        last = row
        while "second" in last:
            last = by_start[last["second"]["i"]]
        lot = trace(day, row, endpoint(last))
        if not check(day, row, lot, endpoint(last)):
            return None
        stats["wave_ends"][last["route"]] += 1
        stats["wave_cost"][lot["status"]] += 1
        exit_net = None
        if last["route"] in ("middle", "jump") and "net" in lot:
            k = endpoint(last)+1
            if k < last["end"]:
                tr = fixed(day, row["first"]["i"]+1, row["side"], STOP)
                exit_net = net(cut(tr, k))
                stats["wave_middle"]["loss" if exit_net < 0 else "flat_or_profit"] += 1
            else:
                stats["wave_middle"][last["limit"]] += 1
        result.append(dict(first=row["first"]["stamp"], last=endpoint(last),
                           count=last["rank"], lot=lot, exit_net=exit_net))
    return result


def review(period):
    index = read("quote_index")
    if index["files"] != [[p.name, p.stat().st_size, p.stat().st_mtime_ns] for p in FILES]:
        return None
    name = f"band_cost_{period}_{STOP}"
    logs = read(name+"_trades")
    units = {d: r["unit"] for d, r in read(f"base_{period}_scale").items()}
    regular, fills = defaultdict(list), defaultdict(list)
    for m, ts in logs.items():
        for t in ts:
            d = t["entry"][:10]
            if m == "base":
                regular[d].append(t)
            if "event" in t:
                fills[d].append((m, t))
    data, waves, costs = {}, {}, defaultdict(Counter)
    stats = {k: defaultdict(Counter) for k in ("all", "first", "daily")}
    groups = defaultdict(list)
    for d, unit in units.items():
        day = get_day(d, index["days"])
        rows = observe(day, regular[d])
        if rows is None:
            return None
        data[d], signals = {}, {}
        for n, r in enumerate(rows):
            a, last = r["first"]["stamp"], endpoint(r)
            lot = trace(day, r, last)
            if not check(day, r, lot, last):
                print("Shadow mismatch", a, flush=True)
                return None
            back = None
            if "back" in r and r["route"] != "jump" and lot["status"] != "invalid":
                j = r["back"]["i"]
                back = trace(prefix(day, j+1), r, j)
                if not check(day, r, back, j):
                    return None
                if "net" in back:
                    groups["back"].append((r, "covered" if back["net"] >= 0 else "below"))
            if r["route"] == "repeat":
                if lot != trace(prefix(day, last+1), r, last):
                    return None
                which = choice(r, lot)
                if which:
                    signals[a] = r, which
                    groups["second"].append((r, which))
            future = equal(day, r, unit)
            data[d][a] = dict(lot=lot, back=back, end=last, outcome=future)
            for key in ("all", "first", "daily"):
                if key == "daily" and n or key == "first" and r["rank"] != 1:
                    continue
                collect(stats[key], r, lot, back, future)
        waves[d] = wave(day, rows, stats["first"])
        if waves[d] is None:
            return None
        loc = {s: i for i, s in enumerate(day.q.stamps)}
        for m, t in fills[d]:
            if t["source"] not in signals:
                return None
            r, which = signals[t["source"]]
            i, j = loc[t["entry"]], loc[t["exit"]]
            if (i != endpoint(r)+1 or t["branch"] != which or t["side"] != -r["side"]):
                return None
            cost = verify(day, t, i, j, STOP, band_side=r["side"])
            if cost is None:
                print("Fill mismatch", d, t, flush=True)
                return None
            v = costs[m]
            v["n"] += 1
            v["cost"] += cost
            v["net"] += t["pnl"]
            v["gross"] += cost+t["pnl"]
            v[t["event"]+"_net"] += t["pnl"]
            v["first"] += int(r["rank"] == 1)
    pairs = [p for k, rows in groups.items() for p in nearest(rows, k, units)]
    checks = read(name+"_checks")["counts"]
    if any(checks[k] != v for k, v in stats["all"]["selected"].items()):
        return None
    write(name+"_paths", data)
    write(name+"_waves", waves)
    write(name+"_comparison", dict(counts=stats, costs=costs, pairs=pairs))
    return period


if __name__ == "__main__":
    with Pool(2) as pool:
        print(pool.map(review, [p[0] for p in PERIODS]))
