"""Study the gap after each regular stop in the frozen daily plans. Money in cents."""
from collections import Counter, defaultdict
from itertools import product

from .m1_baseline import generate
from .m1_execution import anchored, cut, net, order, valid
from .m1_idle_swing import prepare, sessions
from .m1_market import get_day, prefix, quote_index, save


def stopped(day, trade):
    k, side, _, stop, j, price = trade[:6]
    if j >= day.cutoff:
        return False
    original = anchored(day, k, side, stop)
    return original is not None and original[4:6] == (j, price)


def recovered(day, j, side, stop):
    """Read just the first completed bar after the stop, never the stop candle."""
    q = day.q
    mark = int(q.close[j+1]) + (int(q.spread[j+1]) if side < 0 else 0)
    return side*(mark-stop) >= 0


def response(day, j, side):
    k = j+2
    deadline = int(day.times[j])+15
    if k >= day.cutoff or day.times[k] >= deadline:
        return None
    tr = order(day, k, side)
    if not valid(tr):
        return None
    end = min(day.cutoff, int(day.times.searchsorted(deadline)))
    # An exit at the open takes precedence over an intrabar stop in that minute.
    return cut(tr, end) if end <= tr[4] else tr


def describe(day, trade, next_k, *, since=None):
    if trade is None:
        return None
    k, d, _, _, end = trade[:5]
    start = k-2 if since is None else since
    spread = int(day.q.spread[k-1 if d > 0 else end-1])
    return dict(entry=day.q.stamps[k], exit=day.q.stamps[end],
                net=int(net(trade)), gross=int(net(trade))+20*(spread+20)+400,
                missing=int(day.times[end]-day.times[start]-(end-start)),
                conflict=next_k is not None and end >= next_k)


def fixed_entry(day, j, side, delay):
    """Independent single-trade control, even on dates without a baseline re-entry."""
    k = max(j+2, int(day.times.searchsorted(day.times[j]+delay)))
    if k >= day.cutoff:
        return None
    trade = order(day, k, side)
    return trade if valid(trade) else None


def controls(day, j, side, remaining):
    second = remaining[0] if remaining else None
    standard = order(day, second[0], side) if second else None
    opposite = order(day, second[0], -side) if second else None
    return dict(immediate=describe(day, fixed_entry(day, j, side, 2), None, since=j),
                minute32=describe(day, fixed_entry(day, j, side, 32), None, since=j),
                second=describe(day, second, None, since=j),
                standard=describe(day, standard if standard and valid(standard) else None, None, since=j),
                opposite=describe(day, opposite if opposite and valid(opposite) else None, None, since=j))


def observe(day, base, counts):
    rows = []
    base_net = sum(map(net, base))
    for index, trade in enumerate(base):
        k, side, _, stop, j = trade[:5]
        if day.times[k] < 360:
            counts["morning"] += 1
            continue
        if not stopped(day, trade):
            counts["cutoff" if j == day.cutoff else "planned"] += 1
            continue
        counts["stops"] += 1
        next_k = base[index+1][0] if index+1 < len(base) else None
        row = dict(date=day.date, base_net=int(base_net), number=len(rows)+1,
                   side=side, stop=stop, stopped_at=day.q.stamps[j],
                   reentry_minutes=int(day.times[next_k]-day.times[j]) if next_k is not None else None,
                   state="late", reverse=None, retry=None)
        rows.append(row)
        row["remaining_net"] = int(sum(map(net, base[index+1:])))
        if len(rows) == 1:
            if next_k is not None and base[index+1][1] != side:
                print("Unexpected second side", day.date)
                return None
            row.update(controls(day, j, side, base[index+1:]))
        if j+2 >= day.cutoff or day.times[j+2]-day.times[j] >= 15:
            counts["late"] += 1
            continue
        back = recovered(day, j, side, stop)
        if recovered(prefix(day, j+2), j, side, stop) != back:
            return None
        row["state"] = "back" if back else "outside"
        for mode, d in (("reverse", -side), ("retry", side)):
            row[mode] = describe(day, response(day, j, d), next_k)
            if row[mode] is None:
                counts["invalid_"+mode] += 1
            elif row[mode]["conflict"]:
                counts["conflict_"+mode] += 1
    return rows


def stats(rows, mode):
    daily = defaultdict(int)
    original = {}
    gross = n = gaps = continuous = 0
    for row in rows:
        trade = row[mode]
        if trade is None:
            continue
        date = row["date"]
        daily[date] += trade["net"]
        original[date] = row["base_net"]
        gross += trade["gross"]
        n += 1
        if trade["missing"]:
            gaps += 1
        else:
            continuous += trade["net"]
    losses = [d for d in daily if original[d] < 0]
    total = sum(daily.values())
    result = dict(trades=n, days=len(daily), gross=gross, net=total,
                  extra4=total-400*n, extra8=total-800*n, ex_top5=sum(sorted(daily.values())[:-5]),
                  gaps=gaps, continuous=continuous)
    if mode in ("reverse", "retry"):
        result.update(loss_days=len(losses), loss_delta=sum(daily[d] for d in losses),
                      improved=sum(daily[d] > 0 for d in losses),
                      rescued=sum(original[d]+daily[d] > 0 for d in losses),
                      spoiled=sum(original[d] > 0 and original[d]+daily[d] < 0 for d in daily))
    return result


def summarize(rows):
    groups = defaultdict(list)
    for row in rows:
        if row["state"] == "late":
            continue
        for key in product(("all", row["date"][:4]), ("both", row["state"]),
                           ("any", "long" if row["side"] > 0 else "short"),
                           ("all", str(row["number"]))):
            groups["/".join(key)].append(row)
    result = {}
    for key, group in sorted(groups.items()):
        result[key] = {mode: stats(group, mode) for mode in ("reverse", "retry")}
        if key.endswith("/1"):
            for mode in ("immediate", "minute32", "second", "standard", "opposite"):
                result[key][mode] = stats(group, mode)
                # One first stop per date. An absent entry contributes zero to the pair.
                difference = [(r["second"] or {}).get("net", 0)-(r[mode] or {}).get("net", 0)
                              for r in group]
                result[key][mode]["baseline_edge"] = sum(difference)
                result[key][mode]["edge_ex_top5"] = sum(sorted(difference)[:-5])
        if not key.endswith("/all"):
            values = [r["remaining_net"] for r in group if r["reentry_minutes"] is not None]
            result[key]["remaining"] = dict(days=len(values), net=sum(values),
                                            ex_top5=sum(sorted(values)[:-5]))
    return result


def run(records, name):
    counts, rows = Counter(), []
    for day, ref in records:
        base = prepare(day, ref)
        if not base:
            print("Baseline mismatch", day.date)
            return
        events = observe(day, base, counts)
        if events is None:
            print("Prefix mismatch", day.date)
            return
        counts["dates"] += 1
        rows.extend(events)
    print(counts)
    if counts["dates"]:
        print(save(name, dict(counts=counts, events=rows, stats=summarize(rows))))


def earlier():
    """Start historical state independently, without writing to the frozen cache."""
    offsets = quote_index()
    days = (get_day(d, offsets) for d in sorted(offsets) if "2016-10-01" <= d < "2020")
    plans = generate(days, start="2017-01-01")
    if plans:
        for date, ref in plans.items():
            yield get_day(date, offsets), ref


if __name__ == "__main__":
    run(sessions(), "post_stop")
    run(earlier(), "post_stop_early")
