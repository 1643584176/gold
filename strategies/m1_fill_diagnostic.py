"""Optimistic changes to individual realized fills. This never schedules a trade."""
from collections import Counter

import numpy as np

from .m1_execution import anchored, net, order, valid
from .m1_fixed_clock import read, write
from .m1_market import FILES, get_day
from .m1_pass_capacity import TARGET
from .m1_vbt_levels import signatures


WIDTHS = (1, 5, 15, 30)


def sustained(trade, last, times, width):
    """Value at the least favorable open of the best consecutive exit interval."""
    i, side, entry, _, stop_at, _, quotes = trade[:7]
    end = min(stop_at, last)
    if end-i < width:
        return None
    clock = times[i+1:end+1]
    indices = np.flatnonzero(clock[width-1:]-clock[:len(clock)-width+1] == width-1)
    if not indices.size:
        return None
    amounts = (side*(quotes[i+1:end+1]-entry)-30)*20
    windows = np.lib.stride_tricks.sliding_window_view(amounts, width)
    worst = windows.min(axis=1)
    start = int(indices[np.argmax(worst[indices])])
    return int(worst[start]), i+1+start


def best_exit(trade, last):
    """Optimistic open exits before the next booked entry. Respect the original stop."""
    i, side, entry, _, stop_at, _, quotes = trade[:7]
    end = min(stop_at, last)
    best = (net(trade), stop_at) if stop_at <= last else None
    if i < end:
        j = i+1+int(np.argmax(side*quotes[i+1:end+1]))
        pnl = (side*(int(quotes[j])-entry)-30)*20
        if best is None or pnl > best[0]:
            best = pnl, j
    return best


def required(gains, shortfall):
    if shortfall <= 0:
        return 0
    total = 0
    for count, value in enumerate(sorted(gains, reverse=True), 1):
        total += value
        if total >= shortfall:
            return count
    return None


def prefixes(realized, gains):
    """Permit reaching the target at ANY fill, dropping all later trades for free."""
    one = best = running = 0
    edits = None
    for n, pnl in enumerate(realized, 1):
        running += pnl
        available = gains[:n]
        one = max(one, running+max(available))
        best = max(best, running+sum(available))
        needed = required(available, TARGET-running)
        if needed is not None and (edits is None or needed < edits):
            edits = needed
    return dict(best=best, one=one, changes=edits)


def opportunities(day, t, following):
    q = day.q
    i, side, original = q.stamps.index(t["entry"]), t["side"], t["pnl"]
    last = (q.stamps.index(following["entry"])-1 if following
            and following["entry"][:10] == day.date else day.cutoff)
    if last < q.stamps.index(t["exit"]):
        return None
    same = anchored(day, i, side, t["stop"])
    if same is None or same[2] != t["price"]:
        return None
    opposite = order(day, i, -side)
    choices = dict(actual=(original, q.stamps.index(t["exit"])), skip=(0, None))
    for which, tr in (("exit", same), ("reverse", opposite)):
        if valid(tr):
            out = best_exit(tr, last)
            if out is not None:
                choices[which] = out
    if choices.get("exit", (-10**12,))[0] < original:
        return None
    stable = {}
    for w in WIDTHS:
        value = sustained(same, last, day.times, w)
        if value:
            v, j = value
            stable[w] = (v, q.stamps[j], q.stamps[j+w-1])
    return dict(entry=t["entry"], side=side, intervals=stable,
                outcomes={name: (v, q.stamps[j] if j is not None else None)
                          for name, (v, j) in choices.items()})


def run():
    idx, audit = read("quote_index"), read("ten_capacity_audit")
    if not signatures(FILES) == idx["files"] == audit["files"]:
        return None
    logs = read("base_ten_trades")
    books = read("base_ten_books")["base-0-0"][0]
    pos, cases, current = 0, [], None
    for account, gap in zip((a for a in books if a[2] != "pending"), audit["gaps"]["accounts"],
                            strict=True):
        seq = logs[pos:pos+account[7]]
        pos += len(seq)
        if gap["start"] != account[0] or sum(t["pnl"] for t in seq) != gap["net"]:
            return None
        if gap["group"] != "unrealized":
            continue
        trace = []
        for index, t in enumerate(seq):
            if t["ounces"] != 20:
                return None
            d = t["entry"][:10]
            if current is None or current.date != d:
                current = get_day(d, idx["days"])
            row = opportunities(current, t, seq[index+1] if index+1 < len(seq) else None)
            if not row:
                print("Unmatched fill", t["entry"])
                return None
            trace.append(row)
        results = {}
        for mode, keys in (("skip", ("skip",)), ("exit", ("exit",)),
                           ("exit_or_skip", ("skip", "exit")),
                           ("either", ("skip", "exit", "reverse"))):
            gains = []
            for row in trace:
                choices = row["outcomes"]
                actual = choices["actual"][0]
                gains.append(max([actual]+[choices[k][0] for k in keys if k in choices])-actual)
            results[mode] = prefixes([t["pnl"] for t in seq], gains)
        if results["either"]["best"] > gap["original"]:
            return None
        for w in WIDTHS:
            gains = [max(0, row["intervals"][w][0]-row["outcomes"]["actual"][0])
                     if w in row["intervals"] else 0 for row in trace]
            results[f"width_{w}"] = prefixes([t["pnl"] for t in seq], gains)
        if results["width_1"] != results["exit"]:
            return None
        cases.append(dict(start=gap["start"], net=gap["net"], alternatives=results, trades=trace))
    counts = {k: Counter(c["alternatives"][k]["changes"] for c in cases)
              for k in ("skip", "exit", "exit_or_skip", "either", *(f"width_{w}" for w in WIDTHS))}
    print(len(cases), counts)
    return write("ten_fill_diagnostic", dict(counts=counts, cases=cases))


if __name__ == "__main__":
    print(run())
