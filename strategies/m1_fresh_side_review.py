"""Compare only matched second fills and distinguish new movement from old quotes."""
from collections import Counter, defaultdict
from multiprocessing import Pool

from .m1_clock_replay import PERIODS
from .m1_execution import stop_distance
from .m1_fixed_clock import read, write
from .m1_market import FILES, get_day, prefix


PAIRS = (("base", "refresh"), ("carry", "fresh"), ("repeat", "renew"))


def origin(view, stop, side):
    """Partition the existing 120-minute move. The exit bar belongs to the old part."""
    q, end = view.q, len(view.q.close)
    start = end-120
    if start < 0 or stop+1 >= end or view.times[end]-view.times[start] != 120:
        return None
    level = int(q.op[max(start, stop+1)])
    before = side*(level-int(q.op[start]))
    after = side*(int(q.close[-1])-level)
    cutoff = stop_distance(q.close[-1])
    if 2*(before+after) < cutoff:
        return None
    group = "opposed" if after <= 0 else "partial" if 2*after < cutoff else "enough"
    return dict(old=before, new=after, threshold2=cutoff, group=group, overlap=stop >= start)


def review(period):
    name = "fresh_side_"+period+"_0"
    logs = read(name+"_trades")
    events = read(name+"_events")
    index = read("quote_index")
    if index["files"] != [[p.name, p.stat().st_size, p.stat().st_mtime_ns] for p in FILES]:
        return None
    grouped = defaultdict(lambda: defaultdict(list))
    for m, rows in logs.items():
        for t in rows:
            if t["entry"][11:16] >= "06:00" and t["ounces"] == 20:
                grouped[t["entry"][:10]][m].append(t)
    records, counts = {}, defaultdict(Counter)
    for d, e in events.items():
        if not e:
            continue
        row = {}
        if "momentum" in e:
            day = get_day(d, index["days"])
            q = day.q
            k, j = q.stamps.index(e["momentum"]), q.stamps.index(e["exit"])
            move = origin(prefix(day, k), j, e["move_side"])
            if move is None:
                return None
            row["move"] = move
            counts["all_moves"][move["group"]] += 1
            counts["all_moves"]["overlap"] += int(move["overlap"])
        for a, z in PAIRS:
            old, new = grouped[d][a], grouped[d][z]
            if len(new) < 2:
                continue
            t = new[1]
            event = {"refresh": "original", "fresh": "new", "renew": "momentum"}[z]
            if (t["entry"] != e.get(event) or e["exit"] != new[0]["exit"]
                    or e["side"] != new[0]["side"]):
                return None
            if t["side"] == new[0]["side"]:
                continue
            label = "long" if t["side"] > 0 else "short"
            counts[z][label] += 1
            if len(old) < 2 or old[1]["entry"] != t["entry"]:
                counts[z]["unmatched"] += 1
                continue
            if old[1]["side"] == t["side"]:
                return None
            diff = t["pnl"]-old[1]["pnl"]
            row[z] = dict(entry=t["entry"], side=t["side"], hold=old[1]["pnl"],
                          switched=t["pnl"], delta=diff)
            groups = [z+"_"+label]
            if z == "renew":
                groups.append(z+"_"+row["move"]["group"])
            for group in groups:
                out = counts[group]
                out["pairs"] += 1
                out["delta"] += diff
                out["hold"] += old[1]["pnl"]
                out["switched"] += t["pnl"]
        records[d] = row
    write(name+"_review", dict(counts=counts, records=records))
    return period, counts["all_moves"]


if __name__ == "__main__":
    with Pool(2) as pool:
        print(pool.map(review, [args[0] for args in PERIODS]))
