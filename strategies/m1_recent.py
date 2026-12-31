"""Rebuild a cold-start, two-year baseline and separate hindsight ceilings."""
from .m1_baseline import generate
from .m1_clock_replay import replay
from .m1_fixed_clock import OUTPUT, read, write
from .m1_market import FILES, get_day, quote_index
from .m1_pass_capacity import capacity
from .m1_ten_capacity_audit import backward, evaluate
from .m1_vbt_levels import signatures


PERIOD = ("recent", "2024-12-30", "2025-01-07", "2026-12-30")


def ceilings(days, plans):
    """Use only available opens, no risk stops. No part of this enters the plans."""
    daily = {}
    for d in plans:
        day = days[d]
        n, q = day.cutoff, day.q
        bid, spread = q.op[1:n+1], q.spread[:n]
        row = capacity(bid, spread, limits=(1, 2, 3, 4, 8, 16))
        for cost in (0, 20, 40):
            label = f"open_{cost}"
            row[label] = 20*backward((bid+spread+20+cost//2).tolist(),
                                     (bid-20-cost//2).tolist())
            check = row["unlimited"] if not cost else capacity(bid, spread, cost, ())["unlimited"]
            if check != row[label]:
                return None
        del row["unlimited"]
        daily[d] = row
    for key, book in read("base_recent_books").items():
        cost = key.split("-")[-1]
        if any(p > daily[d]["open_"+cost] for d, p in book[-1].items()):
            return None
    results = {}
    for key in next(iter(daily.values())):
        value = evaluate(daily, PERIOD[2], key)
        if not value:
            return None
        print(key, value["bound"]["offsets"][0], flush=True)
        results[key] = value
    return write("recent_capacity", dict(period=PERIOD, days=daily, results=results))


def rebuild():
    _, first, start, end = PERIOD
    index = quote_index(FILES, OUTPUT/"quote_index.json")
    days, closed = {}, []
    rows = gaps = 0
    for d in sorted(index):
        if not first <= d < end:
            continue
        day = get_day(d, index)
        rows += len(day.times)
        gaps += int(((day.times[1:]-day.times[:-1]) > 1).sum())
        if day.cutoff == 0:
            closed.append(d)
            continue
        n = day.cutoff
        if not 1 < n < len(day.times) or day.times[n-1] >= 1320 or day.times[n] >= 1439:
            print("Check cutoff or local day", d)
            return None
        days[d] = day
    warmup = [d for d in days if d < start]
    if len(warmup) != 5 or start not in days or max(days) != "2026-12-29":
        return None
    plans = generate(days.values(), start=start)
    if not plans or list(plans) != [d for d in days if d >= start]:
        return None
    scope = dict(period=PERIOD, files=signatures(FILES), warmup=warmup, rows=rows,
                 intraday_gaps=gaps, closed=closed, sessions=len(plans), last=max(plans))
    print(scope, flush=True)
    write("base_recent_scope", scope)
    write("base_recent_plans", plans)
    if not replay(days, plans, start, "base_recent", writer=write):
        return None
    return ceilings(days, plans)


if __name__ == "__main__":
    print(rebuild())
