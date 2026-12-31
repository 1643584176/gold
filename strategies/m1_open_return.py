"""One optional trade on a new crossing of the session open after an early stop."""
from collections import Counter

from .m1_accounts import limited
from .m1_bollinger_replay import replay
from .m1_execution import cut, net, order, valid
from .m1_fill_diagnostic import sustained
from .m1_fixed_clock import read, write
from .m1_market import get_day, prefix
from .m1_ten_year import PERIOD


MODES = ("base", "cross", "opposite")
END = 345


def crossing(day, k, stopped):
    """After the stop, two consecutive closes cross the open against the initial leg."""
    q = day.q
    origin = int(q.op[0])
    delta = int(q.close[k-1])-origin
    if not delta:
        return None
    side = -1 if delta > 0 else 1
    bound = min(day.cutoff, int(day.times.searchsorted(END)))
    for i in range(stopped+2, bound-1):
        if (day.times[i+1]-day.times[i-1] == 2
                and side*(int(q.close[i-1])-origin) < 0 < side*(int(q.close[i])-origin)):
            return i+1, side
    return None


class OpenStudy:
    def __init__(self):
        self.events = {}
        self.orders = {m: {} for m in MODES[1:]}

    def __call__(self, day, base, distance):
        paths = dict.fromkeys(MODES, base)
        counts = Counter()
        first = base[0]
        k, side, entry, stop, end, exit_price = first[:6]
        bound = min(day.cutoff, int(day.times.searchsorted(END)))
        if day.times[k] < 360 and end < bound and side*(exit_price-stop) <= 0:
            if len(base) < 2 or day.times[base[1][0]] < 360 or bound >= base[1][0]:
                return None
            counts["stopped"] += 1
            event = crossing(day, k, end)
            if event is not None:
                at, direction = event
                viewed = prefix(day, at)
                if crossing(viewed, k, end) != event:
                    return None
                stamp = day.q.stamps[at]
                info = dict(origin=int(day.q.op[0]), early=day.q.stamps[k], side=side,
                            signal=int(day.q.close[k-1]), stop=stop, stopped=day.q.stamps[end],
                            prior=int(day.q.close[at-2]), crossed=int(day.q.close[at-1]),
                            marker=day.q.stamps[at-1], direction=direction, next=day.q.stamps[base[1][0]])
                self.events[stamp] = info
                counts["events"] += 1
                for m, sign in (("cross", direction), ("opposite", -direction)):
                    tr = order(day, at, sign)
                    if not valid(tr):
                        counts[m+"_invalid"] += 1
                        continue
                    if tr[4] >= bound:
                        tr = cut(tr, bound)
                    if end >= at or tr[4] >= base[1][0]:
                        return None
                    paths[m] = (first, tr, *base[1:])
                    info[m] = dict(side=sign, stop=tr[3], end=day.q.stamps[tr[4]], net=net(tr))
        for m in MODES[1:]:
            for t in paths[m]:
                self.orders[m][day.q.stamps[t[0]]] = (*t[1:4], day.q.stamps[t[4]])
        # The extra morning trade is never eligible for defense or minimum-day orders.
        primary = dict.fromkeys(MODES, limited(day, base))
        return paths, dict.fromkeys(MODES, {}), primary, {}, counts


def exit_space(name):
    """Fixed fills only. A profitable counterfactual cannot be booked as a pass."""
    idx = read("quote_index")["days"]
    extra = read(name+"_events")["actual"]["cross"]
    logs = read(name+"_trades")["cross"]
    books = read(name+"_books")["cross-0-0"][0]
    widths = (1, 2, 5, 10, 15, 30)
    fills = {}
    for t in extra:
        stamp = t["entry"]
        day = get_day(stamp[:10], idx)
        i, j = day.q.stamps.index(stamp), day.q.stamps.index(t["exit"])
        tr = order(day, i, t["side"])
        if tr[3] != t["stop"] or tr[2] != t["price"] or j > tr[4]:
            return None
        windows = {}
        for w in widths:
            best = sustained(tr, j, day.times, w)
            if best is not None:
                v, start = best
                windows[w] = v, day.q.stamps[start], day.q.stamps[start+w-1]
        fills[stamp] = dict(entry=stamp, pnl=t["pnl"], exit=t["exit"], widths=windows)
    cursor, report = 0, []
    for a in books:
        seq = logs[cursor:cursor+a[7]]
        cursor += len(seq)
        if sum(t["pnl"] for t in seq) != a[3]:
            return None
        slots = [fills[t["entry"]] for t in seq if t["entry"] in fills]
        if a[2] != "failed_timeout" or not slots:
            continue
        gains = {}
        for w in widths:
            running = maximum = 0
            for t in seq:
                value = t["pnl"]
                item = fills.get(t["entry"])
                if item and w in item["widths"]:
                    value = max(value, item["widths"][w][0])
                running += value
                maximum = max(maximum, running)
            gains[w] = maximum
        report.append(dict(start=a[0], net=a[3], slots=slots, gains=gains))
    if cursor != len(logs):
        return None
    return write(name+"_exit_space", dict(fills=list(fills.values()), timeout=report))


def run():
    study = OpenStudy()
    name = replay((*PERIOD, 0), study="open_return", modes=MODES, builder=study)
    if not name:
        return None
    logs = read(name+"_trades")
    fills = {}
    for mode in MODES[1:]:
        previous = None
        fills[mode] = []
        for t in logs[mode]:
            key = t["entry"]
            row = study.orders[mode].get(key)
            if not row or row[:2] != (t["side"], t["price"]):
                return None
            if t["ounces"] == 20 and (row[2] != t["stop"] or t["exit"] > row[3]):
                return None
            if key in study.events:
                e = study.events[key]
                if (not previous or previous["entry"] != e["early"] or previous["exit"] != e["stopped"]
                        or t["ounces"] != 20 or mode not in e or t["exit"] >= e["next"]):
                    return None
                fills[mode].append(t)
            previous = t
        if not fills[mode]:
            return None
        print(mode, len(study.events), len(fills[mode]), sum(t["pnl"] for t in fills[mode]))
    write(name+"_events", dict(plans=study.events, actual=fills))
    return exit_space(name)


if __name__ == "__main__":
    print(run())
