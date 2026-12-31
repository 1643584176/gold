"""Fixed-date hindsight study. No output here is a signal or an account pass."""
from collections import Counter, defaultdict
from itertools import accumulate

import numpy as np

from .m1_fixed_clock import read, write
from .m1_flat_slots import explain, needed, opportunity, timeline
from .m1_market import FILES, get_day
from .m1_recent import PERIOD
from .m1_ten_capacity_audit import available_days
from .m1_vbt_levels import signatures


def pick(day, left, right, side, occupied=None):
    """Best round trip in [left,right], optionally touching a booked bar."""
    first_exit, last_entry = occupied or (left, right)
    if left >= right or first_exit > right or last_entry < left:
        return None
    q = day.q
    ask = q.op[left:right+1]+q.spread[left-1:right]+20
    bid = q.op[left:right+1]-20
    entry, exit_price = (ask, bid) if side > 0 else (-bid, -ask)
    # For exit j only entries before j and no later than the old exit qualify.
    j0 = max(1, first_exit-left)
    bound = np.minimum(np.arange(j0, len(entry))-1, last_entry-left)
    gains = exit_price[j0:]-np.minimum.accumulate(entry)[bound]
    pos = int(gains.argmax())
    # Even a negative replacement can improve a larger loss in a side-only test.
    i = left+int(entry[:bound[pos]+1].argmin())
    j = left+j0+pos
    return dict(entry=q.stamps[i], exit=q.stamps[j], side=side, net=int(gains[pos])*20,
                gap=bool(np.any(np.diff(day.times[i-1:j+1]) != 1)))


def option(kind, sequence, pos=None, new=None, linked=False, overlap=False):
    return dict(kind=kind, pos=pos, new=new, linked=linked, overlap=overlap,
                net=sum(sequence), peak=max(accumulate(sequence, initial=0)))


def choices(day, trades):
    """The other trades remain bookends, including both of their endpoint bars."""
    loc = {stamp: n for n, stamp in enumerate(day.q.stamps)}
    spans = [(loc[t["entry"]], loc[t["exit"]]) for t in trades]
    amounts = [t["pnl"] for t in trades]
    rows = [option("base", amounts)]
    for n in range(len(trades)+1):
        left = spans[n-1][1]+1 if n else 1
        right = spans[n][0]-1 if n < len(spans) else day.cutoff
        if left > right+1 or any(t["ounces"] != 20 for t in trades):
            return None
        flat = opportunity(day, left, right)
        if flat:
            rows.append(option("flat", amounts[:n]+[flat["net"]]+amounts[n:], n, flat))
        if n == len(trades):
            continue
        old = trades[n]
        start, end = spans[n]
        right = spans[n+1][0]-1 if n+1 < len(spans) else day.cutoff
        if not left <= start <= end <= right:
            return None
        linked = bool(day.times[start] >= 360 and n+1 < len(trades))
        rows.append(option("skip", amounts[:n]+amounts[n+1:], n, linked=linked))
        for kind, side in (("same", old["side"]), ("reverse", -old["side"])):
            for constraint in (None, (start, end)):
                new = pick(day, left, right, side, constraint)
                if not new:
                    break
                overlap = new["entry"] <= old["exit"] and new["exit"] >= old["entry"]
                seq = amounts[:n]+[new["net"]]+amounts[n+1:]
                rows.append(option(kind, seq, n, new, linked, overlap))
                if overlap:
                    break
    return rows


FILTERS = {
    "flat": lambda r: r["kind"] == "flat",
    "skip": lambda r: r["kind"] == "skip",
    "same": lambda r: r["kind"] == "same",
    "reverse": lambda r: r["kind"] == "reverse",
    "swap": lambda r: r["kind"] != "flat",
    "all": lambda r: True,
    "flat_skip": lambda r: r["kind"] in ("flat", "skip"),
    "touch": lambda r: r["kind"] == "flat" or r["overlap"],
    "unlinked": lambda r: not r["linked"],
    "unlinked_touch": lambda r: not r["linked"] and (r["kind"] == "flat" or r["overlap"]),
}


def profile(days, allow):
    """Maximize settled peaks, not just EOD. Never bank a peak as the day's net."""
    bank = best = 0
    costs, gains, selected = [], [], []
    for rows in days:
        eligible = [r for r in rows if r["kind"] == "base" or allow(r)]
        end = max(eligible, key=lambda r: r["net"])
        high = max(eligible, key=lambda r: r["peak"])
        original = rows[0]
        for current in (original, high):
            n = needed(bank+current["peak"], gains)
            if n is not None:
                costs.append(n+int(current is not original))
        best = max(best, bank+sum(gains)+high["peak"])
        bank += original["net"]
        gains.append(end["net"]-original["net"])
        selected.append([rows.index(end), rows.index(high)])
    return dict(best=best, final=bank+sum(gains), changes=min(costs, default=None),
                selected=selected)


def run():
    idx, scope = read("quote_index"), read("base_recent_scope")
    if not (scope["files"] == idx["files"] == signatures(FILES) and tuple(scope["period"]) == PERIOD):
        return None
    logs, accounts = read("base_recent_trades"), read("base_recent_books")["base-0-0"][0]
    sessions = {k: k for k in read("base_recent_plans")}
    cursor, rows, details = 0, [], {}
    for pos, a in enumerate(accounts):
        trades = logs[cursor:cursor+a[7]]
        cursor += len(trades)
        if sum(t["pnl"] for t in trades) != a[3]:
            return None
        if a[2] != "failed_timeout":
            continue
        by_date = defaultdict(list)
        for t in trades:
            by_date[t["entry"][:10]].append(t)
        dates = available_days(sessions, a, accounts[pos-1] if pos else None)
        if not by_date.keys() <= set(dates):
            return None
        original, options = [], []
        for d in dates:
            if d in details:
                return None
            day = get_day(d, idx["days"])
            events = timeline(day, by_date[d])
            candidates = choices(day, by_date[d])
            if events is None or not candidates:
                print("Check timestamps or size", d)
                return None
            original.append(events)
            options.append(candidates)
            details[d] = dict(trades=by_date[d], choices=candidates)
        bank, ref = explain(original)
        caps = {key: profile(options, allow) for key, allow in FILTERS.items()}
        if (bank != a[3] or caps["flat"]["best"] != ref["any"]["best"]
                or caps["flat"]["changes"] != ref["any"]["settled"]
                or any(v["best"] > caps["all"]["best"] for v in caps.values())):
            print("Fixed-date audit failed", a[0])
            return None
        rows.append(dict(start=a[0], end=a[1], net=bank, dates=dates, limits=caps))
    if cursor != len(logs):
        return None
    print(len(rows), "timeouts", len(details), "sessions")
    for key in FILTERS:
        print(key, Counter(a["limits"][key]["changes"] for a in rows))
    return write("recent_replacement", dict(period=PERIOD, accounts=rows, days=details))


if __name__ == "__main__":
    print(run())
