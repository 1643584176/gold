"""Hindsight limits for the current ten-year export. Never produces trade signals."""
from collections import Counter, defaultdict
from datetime import date, timedelta
from itertools import groupby

from .m1_fixed_clock import read, write
from .m1_market import FILES, get_day
from .m1_pass_capacity import TARGET, calendar, unlimited
from .m1_ten_year import PERIOD
from .m1_vbt_levels import signatures
from .m1_vbt_passage import INPUT

COSTS = (0, 20, 40)


def backward(buy, sell, allowed=None):
    """Flat wealth attainable by picking an entry now or waiting; exit can reverse."""
    flat = 0
    best_sell = best_buy = -10**12
    for i in range(len(buy)-1, -1, -1):
        if allowed is None or allowed[i]:
            flat = max(flat, best_sell-buy[i], best_buy+sell[i])
        best_sell = max(best_sell, flat+sell[i])
        best_buy = max(best_buy, flat-buy[i])
    return flat


def daily(day, openings, realized):
    n, q = day.cutoff, day.q
    mask = [0]*n
    for k in openings:
        if not 0 < k < n:
            return None
        mask[k-1] = 2
    original = [0]*n
    for k in realized:
        if not 0 < k < n:
            return None
        original[k-1] = 2
    bid, spread = q.op[1:n+1], q.spread[:n]
    out = {}
    for extra in COSTS:
        buy, sell = bid+spread+20+extra//2, bid-20-extra//2
        for key, allowed in (("open", None), ("grid", mask)):
            best = unlimited(buy, sell, allowed)
            if best != backward(buy.tolist(), sell.tolist(), allowed):
                return None
            out[f"{key}_{extra}"] = 20*best
        if out[f"grid_{extra}"] > out[f"open_{extra}"]:
            return None
        if not extra:
            both = [a or b for a, b in zip(mask, original, strict=True)]
            for key, times in (("original", original), ("combined", both)):
                value = unlimited(buy, sell, times)
                if value != backward(buy.tolist(), sell.tolist(), times):
                    return None
                out[key] = value*20
            if not max(out["grid_0"], out["original"]) <= out["combined"] <= out["open_0"]:
                return None
    # Also allow the first open and pretend every spread is at its minimum.
    raw = q.op[:n+1]
    out["floor"] = 20*unlimited(raw+40, raw-20)
    if out["floor"] < out["open_0"]:
        return None
    return out


def witnesses(profits, start, target=TARGET, width=14, warm=13):
    """Each disjoint block of width consecutive impossible starts forces a failure.

    The last start must expire strictly before the end of the data. The first
    possible start is delayed to cover all offsets. Groups disjoint in START
    dates suffice: the accounts cannot skip width consecutive calendar dates.
    """
    running = [0]
    for p in profits:
        running.append(running[-1]+p)
    rows = []
    for i in range(warm, len(profits)-width):
        total = running[i+width]-running[i]
        if total < target:
            rows.append((i, total))
    spans = []
    for _, run in groupby(enumerate(rows), key=lambda x: x[1][0]-x[0]):
        seq = [r for _, r in run]
        at = lambda i: (start+timedelta(days=i)).isoformat()
        spans.append(dict(first=at(seq[0][0]), last=at(seq[-1][0]), starts=len(seq),
                          forced=len(seq)//width, high=max(p for i, p in seq),
                          low=min(p for i, p in seq)))
    return dict(insufficient=len(rows), tested=max(0, len(profits)-width-warm),
                forced=sum(s["forced"] for s in spans), runs=spans)


def independent_score(profits, wins, failed, target=TARGET, minimum=4):
    """Forward optimization. A positive score would disprove the reported optimum."""
    n = len(profits)
    free, spent = [None]*(n+14), [None]*(n+14)
    free[0] = 0
    result = -10**12
    for i in range(n):
        for used, score in ((False, free[i]), (True, spent[i])):
            if score is None:
                continue
            if i+14 >= n:
                result = max(result, score)
            elif free[i+14] is None or score-wins > free[i+14]:
                free[i+14] = score-wins
            total = count = 0
            for j in range(i+int(used), min(i+14, n)):
                if profits[j] is None:
                    continue
                count += 1
                total += profits[j]
                if count >= minimum and total >= target:
                    if spent[j] is None or spent[j] < score+failed:
                        spent[j] = score+failed
    return result


def evaluate(days, begin, label):
    start = date.fromisoformat(begin)
    n = (date.fromisoformat(max(days))-start).days+1
    ps = [days.get((start+timedelta(days=i)).isoformat(), {}).get(label) for i in range(n)]
    cert = witnesses([p or 0 for p in ps], start)
    result = calendar(days, begin, label)
    for offset, r in enumerate(result["offsets"]):
        if (r["timeouts"] < cert["forced"] or r["wins"]*4 > len(days)
                or independent_score(ps[offset:], r["wins"], r["timeouts"]) != 0):
            return None
    return dict(bound=result, impossible=cert)


def check_ledgers(days):
    """Every realized daily result is bounded, even for micro and defensive days."""
    checked = 0
    for name in ["base", "passage4_break", "passage4_return", "passage8_break", "passage8_return"]:
        source = "base_ten_books" if name == "base" else name+"_ten_0_books"
        for k, book in read(source).items():
            mode, _, cost = k.split("-")
            if mode == "base" and name != "base":
                continue
            cap = ("open_" if mode == "base" else "grid_")+cost
            for d, profit in book[-1].items():
                if profit > days[d][cap]:
                    print("Exceeded capacity", name, k, d, profit, days[d][cap])
                    return None
                checked += 1
    return checked


def available_days(days, account, previous):
    """The previous winner occupies its entire final session, even after closing."""
    start = date.fromisoformat(account[0][:10])
    used = bool(previous and previous[2] == "target_reached" and previous[1][:10] == account[0][:10])
    return [days[d] for i in range(int(used), 14)
            if (d := (start+timedelta(days=i)).isoformat()) <= account[1][:10] and d in days]


def account_gaps(days):
    """Nested sets of possible entries over the SAME realized baseline accounts."""
    groups, accounts = Counter(), []
    baseline = read("base_ten_books")["base-0-0"][0]
    for pos, a in enumerate(baseline):
        if a[2] == "pending":
            continue
        daily_rows = available_days(days, a, baseline[pos-1] if pos else None)
        caps = {key: sum(day[key] for day in daily_rows)
                for key in ("open_0", "combined", "grid_0", "original")}
        if not a[3] <= caps["original"] <= caps["combined"] <= caps["open_0"]:
            return None
        reason = next((k for k in ("open_0", "combined", "original") if caps[k] < TARGET),
                      "passed" if a[2] == "target_reached" else "unrealized")
        groups[reason] += 1
        accounts.append(dict(start=a[0], end=a[1], status=a[2], net=a[3], group=reason, **caps))
    return dict(groups=groups, accounts=accounts)


def run():
    idx, grid = read("quote_index"), read(INPUT)
    _, _, begin, end = PERIOD
    if not signatures(FILES) == idx["files"] == grid["files"]:
        return None
    days, timestamps = {}, defaultdict(set)
    for trade in read("base_ten_trades"):
        timestamps[trade["entry"][:10]].add(trade["entry"])
    for d in sorted(idx["days"]):
        if not begin <= d < end:
            continue
        day = get_day(d, idx["days"])
        if day.cutoff == 0:
            continue
        if (not 1 < day.cutoff < len(day.times) or day.times[day.cutoff-1] >= 22*60
                or day.times[day.cutoff] >= 1439):
            return None
        entries = {item[0] for group in grid["days"][d].values() for item in group["items"]}
        realized = {day.q.stamps.index(stamp) for stamp in timestamps[d]}
        row = daily(day, entries, realized)
        if not row:
            print("Invalid daily bound", d)
            return None
        days[d] = row
    if list(days) != list(grid["days"]) or list(days) != list(read("base_ten_plans")):
        return None
    checks = check_ledgers(days)
    if not checks:
        return None
    print("Reconciled", checks, "daily ledger entries", flush=True)
    gaps = account_gaps(days)
    if not gaps:
        return None
    print("Fixed account dates", gaps["groups"], flush=True)
    results = {}
    for label in ("open_0", "grid_0", "open_20", "grid_20", "open_40", "grid_40", "floor"):
        value = evaluate(days, begin, label)
        if not value:
            print("Schedule mismatch", label)
            return None
        print(label, value["bound"]["offsets"][0], value["impossible"]["forced"], flush=True)
        results[label] = value
    return write("ten_capacity_audit", dict(period=PERIOD, files=idx["files"], days=days, gaps=gaps,
                                            results=results, checked=checks))


if __name__ == "__main__":
    print(run())
