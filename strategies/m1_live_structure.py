"""Monitor confirmed price structure from the first regular signal through retries."""
from collections import Counter

from .m1_accounts import limited
from .m1_bollinger_replay import replay
from .m1_box_reentry import tails
from .m1_directional import changes
from .m1_execution import cut, net, order, stop_distance, valid
from .m1_fixed_clock import read, write
from .m1_market import prefix
from .m1_recent import PERIOD
from .m1_reverse_signals import mirror


MODES = ("base", "watch", "retry", "both", "turn", "renew")


def track(prices, times, unit):
    """Return live direction, launch pivot, broken level and confirmation bar per close."""
    states = []
    start = 0
    while start < len(prices):
        end = start+1
        while end < len(prices) and times[end]-times[end-1] == 1:
            end += 1
        turns = iter(changes(prices[start:end], unit))
        upcoming = next(turns, None)
        pivots = []
        armed = live = None
        for j in range(start, end):
            p = prices[j]
            if live and live[0]*(p-live[1]) <= 0:
                live = None
            if upcoming and j == start+upcoming[1]:
                pivot, _, side = upcoming
                pivots.append(prices[start+pivot])
                armed = None
                if len(pivots) >= 3:
                    a, b, c = pivots[-3:]
                    if side*(c-a) > 0:
                        armed = side, c, b
                upcoming = next(turns, None)
            if armed and armed[0]*(p-armed[2]) > 0:
                live = (*armed, j)
                armed = None
            states.append(live)
        start = end
    return states


def stream(day, start, unit):
    n = min(len(day.q.close), day.cutoff)
    result = track(day.q.close[start:n].tolist(), day.times[start:n].tolist(), unit)
    return [None]*start+[(*row[:3], start+row[3]) if row else None for row in result]


def opposite(states, times, trade):
    k, side, _, _, end = trade[:5]
    for j in range(k, end):
        signal = states[j]
        if signal and signal[0] != side and signal[3] == j and times[j+1]-times[j] == 1:
            return j+1
    return None


def second_path(day, base, pos, state):
    """Use the live direction at the actual retry time, and rebuild any dependent third."""
    head = base[:pos+1]
    if state is None:
        return head, "flat"
    second = base[pos+1]
    if state[0] == second[1]:
        return base, "same"
    candidate = mirror(day, second)
    if not valid(candidate):
        return head, "invalid"
    rest = tails(day, base[pos], candidate)
    return (head+rest if rest else None), "flip"


def rebuild(day, head, first, states, unit):
    """Start a fresh price path after each exit. At most three regular trades."""
    seq = head
    start = first[0]-1
    trade = first
    decisions = []
    for n in range(3):
        if n:
            start = seq[-1][4]+1
            if start >= day.cutoff-1:
                break
            states = stream(day, start, unit)
            j = next((i for i in range(start, day.cutoff-1)
                      if states[i] and states[i][3] == i and day.times[i+1]-day.times[i] == 1), None)
            if j is None:
                break
            if stream(prefix(day, j+1), start, unit) != states[:j+1]:
                return None, None
            trade = order(day, j+1, states[j][0])
            if not valid(trade):
                break
        i = opposite(states, day.times, trade)
        changed = i is not None and i < day.cutoff
        if changed:
            if stream(prefix(day, i), start, unit) != states[:i]:
                return None, None
            trade = cut(trade, i)
        seq += (trade,)
        decisions.append(dict(entry=day.q.stamps[trade[0]], exit=day.q.stamps[trade[4]],
                              side=trade[1], cut=changed, pnl=net(trade)))
    return seq, decisions


class Monitor:
    def __init__(self):
        self.events = {}

    def __call__(self, day, base, distance):
        pos = int(day.times[base[0][0]] < 360)
        first = base[pos]
        start = first[0]-1
        q = day.q
        unit = max(3*int(q.spread[start]), (stop_distance(q.close[start])+3)//4)
        states = stream(day, start, unit)
        counts = Counter()
        info = dict(unit=unit, cuts={}, retry=None, turn=None)
        self.events[day.date] = info
        checked = set()

        def verified(i):
            if i not in checked:
                if stream(prefix(day, i), start, unit) != states[:i]:
                    return False
                checked.add(i)
            return True

        def monitor(seq, mode):
            for n, trade in enumerate(seq[pos:], pos):
                i = opposite(states, day.times, trade)
                if i is None or i >= day.cutoff:
                    continue
                if not verified(i):
                    return None
                closed = cut(trade, i)
                out = seq[:n]+(closed,)
                sign, launch, level, _ = states[i-1]
                info["cuts"][mode] = dict(entry=q.stamps[trade[0]], exit=q.stamps[i],
                                           signal=q.stamps[i-1], pnl=net(closed),
                                           side=sign, launch=launch, level=level)
                counts[mode+"_cut"] += 1
                if mode != "turn" or i+1 >= day.cutoff or day.times[i+1]-day.times[i] != 1:
                    return out
                # The exit minute must close beyond the same level before a new order.
                if not verified(i+1):
                    return None
                if not states[i] or states[i][0] != sign or sign*(int(q.close[i])-level) <= 0:
                    return out
                reverse = order(day, i+1, sign)
                if not valid(reverse):
                    return out
                again = opposite(states, day.times, reverse)
                if again is not None and again < day.cutoff:
                    if not verified(again):
                        return None
                    reverse = cut(reverse, again)
                info["turn"] = q.stamps[i+1]
                counts["reversal"] += 1
                return out+(reverse,)
            return seq

        retry = base
        if len(base) > pos+1:
            k = base[pos+1][0]
            if not verified(k):
                return None
            state = states[k-1] if day.times[k]-day.times[k-1] == 1 else None
            retry, action = second_path(day, base, pos, state)
            if not retry:
                return None
            counts["retry_"+action] += 1
            info["retry"] = dict(entry=q.stamps[k], side=base[pos+1][1], action=action,
                                 signal=q.stamps[state[3]] if state else None)
        renew, info["renew"] = rebuild(day, base[:pos], first, states, unit)
        paths = dict(base=base, retry=retry, watch=monitor(base, "watch"),
                     both=monitor(retry, "both"), turn=monitor(retry, "turn"), renew=renew)
        if any(not seq or any(a[4] >= b[0] for a, b in zip(seq, seq[1:])) for seq in paths.values()):
            return None
        primary = dict.fromkeys(MODES, limited(day, base))
        return paths, dict.fromkeys(MODES, {}), primary, {}, counts


def run():
    builder = Monitor()
    name = replay((*PERIOD, 0), study="structure", modes=MODES, builder=builder)
    if not name:
        return None
    logs = read(name+"_trades")
    actual = {}
    for mode in MODES[1:]:
        counts = Counter()
        for tr in logs[mode]:
            if tr["ounces"] != 20:
                continue
            note = builder.events[tr["entry"][:10]]
            if mode == "renew":
                for n, row in enumerate(note["renew"]):
                    if tr["entry"] == row["entry"] and tr["side"] == row["side"]:
                        counts["reentry"] += int(n > 0)
                        counts["cut"] += int(row["cut"] and tr["exit"] == row["exit"]
                                             and tr["pnl"] == row["pnl"])
                continue
            close = note["cuts"].get(mode)
            if (close and tr["entry"] == close["entry"] and tr["exit"] == close["exit"]
                    and tr["pnl"] == close["pnl"]):
                counts["cut"] += 1
            retry = note["retry"]
            if mode == "turn" and tr["entry"] == note["turn"]:
                counts["reversal"] += 1
                counts["reversal_net"] += tr["pnl"]
            elif (mode != "watch" and retry and tr["entry"] == retry["entry"]
                  and tr["side"] != retry["side"]):
                counts["changed_retry"] += 1
        if not counts:
            return None
        actual[mode] = counts
        print(mode, counts)
    return write(name+"_events", dict(period=PERIOD, planned=builder.events, actual=actual))


if __name__ == "__main__":
    print(run())
