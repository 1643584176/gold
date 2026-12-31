"""Hindsight audit of the recent entry sets. Never exports orders or a trade plan."""
from collections import Counter
from datetime import date, timedelta

import numpy as np

from .m1_fixed_clock import read, write
from .m1_idle_swing import prepare
from .m1_pass_capacity import TARGET, unlimited
from .m1_recent import PERIOD
from .m1_recent_quotes import sessions
from .m1_ten_capacity_audit import COSTS, available_days, evaluate


NAME = "weave_capacity_recent"
PROFILE = "outside_profile_recent_0_"
GATE = "reentry_gate_recent_0_"
SOURCES = ("outside_profile", "outside_count", "equal_count", "outside_exit",
           "outside_queue", "reentry_gate")


def grids(day, base, profile, gate):
    """Include even ineligible delayed replacements to avoid understating the upper bound."""
    index = {stamp: k for k, stamp in enumerate(day.q.stamps)}
    fixed = {tr[:2] for tr in base}
    queue = fixed | {(k+1, side) for k, side in fixed if k+1 < day.cutoff}
    plan = profile["plans"]["weave_apart"]
    booked = {(index[t], r[0]) for path in ("full", "reduced") for t, r in plan[path].items()}
    raw = {(r["k"], r["side"]) for r in profile["events"].values()}
    breaks = {(r[field], r["side"]) for r in gate["events"].values()
              for field in ("first", "pullback") if field in r}
    if (not raw <= breaks or not booked <= queue | raw
            or set(plan["eligible"]) != set(profile["events"])
            or any(day.q.stamps[r["k"]] != t for t, r in profile["events"].items())
            or any(day.q.stamps[r[f]] != r["opens"][f] for r in gate["events"].values()
                   for f in ("first", "pullback") if f in r)):
        return None
    return dict(base=fixed, booked=booked, raw=queue | raw, expanded=queue | breaks)


def mask(n, entries):
    result = [0]*n
    for k, side in entries:
        if not 0 < k < n or side not in (-1, 1):
            return None
        result[k-1] = side if result[k-1] in (0, side) else 2
    return result


def backward(ask, bid, allowed):
    """Value each entry against strictly later exits, including the option to reverse there."""
    flat = 0
    best_sell = best_buy = -10**12
    for i in range(len(allowed)-1, -1, -1):
        if allowed[i] in (1, 2):
            flat = max(flat, best_sell-ask[i])
        if allowed[i] in (-1, 2):
            flat = max(flat, best_buy+bid[i])
        best_sell = max(best_sell, flat+bid[i])
        best_buy = max(best_buy, flat-ask[i])
    return flat


def quotes(day, cost=0):
    q, n = day.q, day.cutoff
    bid = q.op[1:n+1]
    return bid+q.spread[:n]+20+cost//2, bid-20-cost//2


def daily(day, sets, reference):
    n = day.cutoff
    if day.times[n-1] >= 1320 or day.times[n] >= 1439:
        return None
    masks = {}
    for label, pairs in sets.items():
        grid = mask(n, pairs)
        if grid is None:
            return None
        masks[label] = grid
        masks[label+"_free"] = [2 if i else 0 for i in grid]
    row = {}
    for cost in COSTS:
        ask, bid = quotes(day, cost)
        a, b = ask.tolist(), bid.tolist()
        values = {}
        for key, allowed in masks.items():
            # New costs can change the actual full plan. Compare before blocking instead.
            if cost and key.startswith("booked"):
                continue
            best = unlimited(ask, bid, allowed)
            if backward(a, b, allowed) != best:
                return None
            values[key] = 20*best
        values["open"] = 20*unlimited(ask, bid)
        if values["open"] != reference[f"open_{cost}"]:
            return None
        for suffix in ("", "_free"):
            if not (max(values["base"+suffix], values.get("booked"+suffix, 0))
                    <= values["raw"+suffix] <= values["expanded"+suffix] <= values["open"]):
                return None
        if any(values[k] > values[k+"_free"] for k in sets if k in values):
            return None
        if cost and any(value > row[f"{k}_{cost-20}"] for k, value in values.items()):
            return None
        row.update({f"{k}_{cost}": v for k, v in values.items()})
    return row


def extra_curve(markets, target=TARGET):
    """Optimal profit with up to m extra entry times across the entire account.

    Both directions are free at each booked time. At layer m the last paid
    entry comes from layer m-1 at the same open. Then propagate any sequence
    of free entries. Days share cash only, never open positions.
    """
    prior = []
    totals = []
    for _ in range(1+sum(len(a)-1 for a, _, _ in markets)):
        bank = 0
        current = []
        for j, (ask, bid, booked) in enumerate(markets):
            wealth = np.full(len(ask), bank, dtype=np.int64)
            if prior:
                prev = prior[j]
                up = bid+np.maximum.accumulate(prev-ask)
                down = np.maximum.accumulate(prev+bid)-ask
                wealth = np.maximum.accumulate(np.maximum(wealth, np.maximum(up, down)))
            for k in sorted(booked):
                gain = np.maximum(bid[k:]-ask[k], bid[k]-ask[k:])
                wealth[k:] = np.maximum(wealth[k:], wealth[k]+np.maximum.accumulate(gain))
            current.append(wealth)
            bank = int(wealth[-1])
        totals.append(20*bank)
        if totals[-1] >= target:
            break
        if prior and all(np.array_equal(a, b) for a, b in zip(current, prior, strict=True)):
            break
        prior = current
    return totals


def verify_extra(markets, budget):
    """Independent forward scan by quote, starting a new position consumes a slot."""
    cash = [0]*(budget+1)
    for ask, bid, booked in markets:
        long = [-10**12]*len(cash)
        short = long.copy()
        for k, (a, b) in enumerate(zip(ask.tolist(), bid.tolist(), strict=True)):
            charge = int(k not in booked)
            for m in range(len(cash)):
                cash[m] = max(cash[m], long[m]+b, short[m]-a)
                if m >= charge:
                    long[m] = max(long[m], cash[m-charge]-a)
                    short[m] = max(short[m], cash[m-charge]+b)
    return [20*v for v in cash]


def account_audit(rows, markets, ledger, trades):
    """Hold real timeout dates fixed to identify where moving entry times is necessary."""
    results = []
    for i, account in enumerate(ledger):
        if account[2] == "pending":
            continue
        seq = available_days(rows, account, ledger[i-1] if i else None)
        values = {k: sum(v[k] for v in seq) for k in rows[PERIOD[2]] if k.endswith("_0")}
        fills = [t for t in trades if account[0] <= t["entry"] <= account[1]]
        winners = sum(max(0, t["pnl"]) for t in fills)
        if (len(fills) != account[7] or sum(t["pnl"] for t in fills) != account[3]
                or winners > values["booked_0"]):
            return None
        if account[2] != "failed_timeout":
            continue
        curve = [values["booked_free_0"]]
        if curve[0] < TARGET:
            entries = available_days(markets, account, ledger[i-1] if i else None)
            curve = extra_curve(entries)
            if (curve[0] != values["booked_free_0"] or not TARGET <= curve[-1] <= values["open_0"]
                    or curve != verify_extra(entries, len(curve)-1)):
                return None
        results.append(dict(start=account[0], end=account[1], actual=account[3],
                            winners=winners, capacity=values, extra=len(curve)-1, curve=curve))
    return results


def check_ledgers(rows):
    checks = 0
    for study in SOURCES:
        for key, book in read(study+"_recent_0_books").items():
            mode, _, cost = key.split("-")
            grid = "expanded" if study == "reentry_gate" else "raw"
            if mode == "base":
                grid = "base"
            elif mode == "weave_apart" and cost == "0":
                grid = "booked"
            label = grid+"_"+cost
            for d, profit in book[-1].items():
                if profit > rows[d][label]:
                    print("Ledger exceeds ceiling", study, key, d, profit, rows[d][label])
                    return None
                checks += 1
    return checks


def previous_capacity(rows, start, key):
    """Only completed dates before the new account, even if it starts after a win."""
    end = date.fromisoformat(start[:10])
    begin = end-timedelta(days=14)
    if begin.isoformat() < min(rows):
        return None
    return sum(rows.get((begin+timedelta(days=i)).isoformat(), {}).get(key, 0)
               for i in range(14))


def persistence(rows, ledger, key):
    """Does a shortage visible before opening identify the onset of another shortage?"""
    samples = []
    previous_short = None
    tally = Counter()
    for i, a in enumerate(ledger):
        if a[2] == "pending":
            continue
        past = previous_capacity(rows, a[0], key)
        seq = available_days(rows, a, ledger[i-1] if i else None)
        capacity = sum(r[key] for r in seq)
        short = capacity < TARGET
        if a[3] > capacity or (short and a[2] == "target_reached"):
            return None
        if past is not None:
            low, onset = past < TARGET, short and previous_short is False
            group = "low" if low else "normal"
            tally[group] += 1
            tally[group+"_short"] += int(short)
            tally[group+"_pass"] += int(a[2] == "target_reached")
            tally[group+"_onset"] += int(onset)
            samples.append(dict(start=a[0], prior=past, capacity=capacity, status=a[2],
                                low=low, short=short, onset=onset))
        previous_short = short
    return dict(tally=tally, samples=samples)


def audit():
    days = sessions()
    base, ref = read("base_recent_plans"), read("recent_capacity")
    profile, gate = read(PROFILE+"events"), read(GATE+"events")
    if (not days or tuple(ref["period"]) != PERIOD
            or any(list(d) != list(days) for d in (base, ref["days"], profile, gate))):
        return None
    rows, markets, counts = {}, {}, Counter()
    for d, day in days.items():
        original = prepare(day, base[d])
        if not original:
            return None
        sets = grids(day, original, profile[d], gate[d])
        if not sets:
            print("Inconsistent signals", d)
            return None
        row = daily(day, sets, ref["days"][d])
        if row is None:
            print("Inconsistent capacity", d)
            return None
        rows[d] = row
        markets[d] = (*quotes(day), {k-1 for k, _ in sets["booked"]})
        counts.update({name: len({k for k, _ in entries}) for name, entries in sets.items()})
        counts["signals"] += len(profile[d]["events"])
        counts["first"] += len(gate[d]["events"])
        counts["pullback"] += sum("pullback" in r for r in gate[d]["events"].values())
    checked = check_ledgers(rows)
    books = read(PROFILE+"books")
    ledger = books["weave_apart-0-0"][0]
    failures = account_audit(rows, markets, ledger, read(PROFILE+"trades")["weave_apart"])
    if not checked or failures is None:
        return None
    print("Signals", counts, "ledger days", checked, flush=True)
    print("Fixed timeouts", len(failures), Counter(a["extra"] for a in failures), flush=True)
    history = {}
    for key in ("booked_0", "booked_free_0"):
        history[key] = [persistence(rows, books[f"weave_apart-{i}-0"][0], key) for i in range(14)]
        if not all(history[key]):
            return None
    windows = read(PROFILE+"windows")["weave_apart"]
    last = date.fromisoformat(max(days))-timedelta(days=13)
    if [a[0][:10] for a in windows] != [d for d in days if d <= last.isoformat()]:
        return None
    spans = {}
    for start, end, status, profit, *_ in windows:
        first = start[:10]
        # The ledger may finish early. An upper bound gets all 14 calendar days.
        due = (date.fromisoformat(first)+timedelta(days=13)).isoformat()
        if not first <= end[:10] <= due or (status != "target_reached" and end[:10] != due):
            return None
        part = [r for d, r in rows.items() if first <= d <= due]
        totals = {k: sum(r[k] for r in part) for k in rows[first]}
        if profit > totals["booked_0"]:
            return None
        spans[first] = totals
    results = {}
    for label in rows[PERIOD[2]]:
        value = evaluate(rows, PERIOD[2], label)
        if not value or (label.startswith("open_") and value != ref["results"][label]):
            return None
        value["short"] = [d for d, totals in spans.items() if totals[label] < TARGET]
        value["worst"] = min(spans, key=lambda d: spans[d][label])
        offsets = value["bound"]["offsets"]
        print(label, offsets[0]["wins"], offsets[0]["ended"],
              round(100*max(r["rate"] for r in offsets), 2), len(value["short"]),
              value["worst"], spans[value["worst"]][label], flush=True)
        results[label] = value
    return write(NAME, dict(period=PERIOD, counts=counts, checked=checked, days=rows,
                            timeouts=failures, spans=spans, results=results, history=history))


if __name__ == "__main__":
    print(audit())
