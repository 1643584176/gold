"""Look for a direct return through a price band crossed by a profitable regular order."""
from collections import Counter

from .m1_clock_replay import PERIODS, replay
from .m1_execution import costlier, cut, net, order, valid
from .m1_fixed_clock import load, read, write
from .m1_idle_swing import prepare
from .m1_market import prefix
from .m1_recover31 import paired


MODES = ("distance", "direct", "reverse")


def signal(view, k, side, unit):
    """Compare equal price distances. Clip overshoots, count every backtrack."""
    prices = [side*int(view.q.op[k])]
    top = 0
    for i, price in enumerate(view.q.close[k:].tolist(), k):
        if i > k and view.times[i] != view.times[i-1]+1:
            return None
        prices.append(side*price)
        if prices[-1] >= prices[top]:
            top = len(prices)-1
        edge = prices[top]-2*unit
        if prices[top]-prices[0] < 4*unit or prices[-1] > edge:
            continue
        start = top-1
        while prices[start] > edge:
            start -= 1
        # Compare the last upward crossing to the first trip back to that level.
        prices[start] = prices[-1] = edge
        travel = [abs(a-b) for a, b in zip(prices[start:], prices[start+1:])]
        return dict(bar=i, peak=k+top-1, level=side*edge,
                    push=sum(travel[:top-start]), back=sum(travel[top-start:]))
    return None


def confirmed(view, j, side, edge):
    """A reversal requires another completed close beyond the lost level after exit."""
    return side*(int(view.q.close[j])-edge) < 0


def inspect(day, trades, unit):
    # A protective stop in minute j means only closes up to j-1 were actionable.
    for n, trade in enumerate(trades):
        k, side, entry, stop, end = trade[:5]
        if day.times[k] < 360 or end <= k:
            continue
        found = signal(prefix(day, end), k, side, unit)
        if not found:
            continue
        j = found["bar"]+1
        if j >= day.cutoff or day.times[j] != day.times[j-1]+1:
            continue
        if signal(prefix(day, j), k, side, unit) != found:
            return None
        flat = cut(trade, j)
        row = dict(**found, unit=unit, leg=n, side=side, price=entry, entry=day.q.stamps[k],
                   peak_time=day.q.stamps[found["peak"]], signal=day.q.stamps[j-1],
                   exit=day.q.stamps[j], old_exit=day.q.stamps[end], stop=stop,
                   direct=found["back"] < found["push"], bank=net(flat),
                   hold=sum(net(t) for t in trades[n:]), follow=None)
        if (row["direct"] and j+1 < day.cutoff and day.times[j+1] == day.times[j]+1
                and side*(int(trade[6][j])-stop) > 0
                and confirmed(prefix(day, j+1), j, side, row["level"])):
            other = order(day, j+1, -side)
            if valid(other):
                row.update(follow=day.q.stamps[j+1], follow_pnl=net(other),
                           follow_end=day.q.stamps[other[4]])
        return row
    return {}


def replace(day, trades, row, mode):
    if not row or (mode != "distance" and not row["direct"]):
        return trades
    n, j = row["leg"], row["bar"]+1
    tr = trades[n]
    out = (*trades[:n], cut(tr, j))
    if mode == "reverse" and row["follow"]:
        other = order(day, j+1, -tr[1])
        extra = tr[1]*(tr[2]-row["price"])
        out += (costlier(other, extra) if extra else other,)
    return out


def measure(name, reference, events, mode):
    books = read(name+"_books")
    base = read(reference+"_books")
    fills = {t["entry"]: t for t in read(name+"_trades")}
    changes = {key: paired(base[key][-1], b[-1]) for key, b in books.items()}
    outcomes = Counter()
    for date, event in events.items():
        if mode != "distance" and not event["direct"]:
            continue
        t = fills.get(event["entry"])
        taken = t and t["exit"] == event["exit"] and t["pnl"] == event["bank"]
        event["actual"] = bool(taken)
        outcomes["signals"] += 1
        outcomes["same_end"] += int(event["old_exit"] == event["exit"])
        outcomes["filled"] += int(bool(taken))
        if mode == "reverse" and event["follow"]:
            outcomes["reverse_signals"] += 1
            second = fills.get(event["follow"])
            if second and second["side"] == -event["side"] and second["ounces"] == 20:
                if not taken:
                    print("Unmatched reversal", date)
                    return None
                outcomes["reverse_fills"] += 1
                outcomes["reverse_net"] += second["pnl"]
                event["reverse_actual"] = second
    print(name, outcomes, changes["base-0-0"], flush=True)
    return write(name+"_events", dict(rows=events, counts=outcomes, changes=changes))


def run(mode):
    index = read("quote_index")["days"]
    for period, _, start, end in PERIODS:
        ref, name = "base_"+period, mode+"_"+period
        plans, scale = read(ref+"_plans"), read(ref+"_scale")
        days = load(index, start, end)
        if days.keys() != plans.keys():
            return
        events = {}
        for d, day in days.items():
            row = inspect(day, prepare(day, plans[d]), scale[d]["unit"])
            if row is None:
                print("Signal mismatch", d)
                return
            if row:
                events[d] = row
        def alternative(day, seq):
            return replace(day, seq, events.get(day.date), mode)
        if not replay(days, plans, start, name, exit_plan=alternative, writer=write):
            return
        if not measure(name, ref, events, mode):
            return
        del days
    return True


if __name__ == "__main__":
    import sys
    for variant in sys.argv[1:] or MODES:
        if variant not in MODES or not run(variant):
            break
