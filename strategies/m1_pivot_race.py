"""Track two frozen launch levels during a live trade. Prices and P&L in cents."""
from collections import Counter
from copy import copy

from .m1_accounts import limited
from .m1_bollinger_replay import replay
from .m1_execution import anchored, cut, net
from .m1_fixed_clock import read, write
from .m1_live_structure import stream
from .m1_market import get_day, prefix
from .m1_recent import PERIOD
from .m1_retry_path import verify_slot
from .m1_setup import next_signal
from .m1_two_directions import Major, direction, step


TRIGGERS = ("breach", "extend")
MODES = ("base", *TRIGGERS, "breach_paper", "extend_paper")


def conflicts(day, big, small, k, side, end):
    """An inherited conflict and the first new opposing confirmation are separate cohorts."""
    found = {}
    if (day.times[k]-day.times[k-1] == 1 and direction(big[k-1]) == side
            and direction(small[k-1]) == -side):
        found["entry"] = k-1
    for j in range(k, end):
        if (direction(small[j]) == -side and small[j][3] == j
                and day.times[j+1]-day.times[j] == 1):
            if direction(big[j]) == side:
                found["fresh"] = j
            break
    return found


def race(day, side, start, end, lower, upper, *, second=False, touches=False):
    """Levels in side-adjusted coordinates. Stop/exit bar is excluded from observations."""
    q = day.q
    for j in range(start+1, end):
        if day.times[j]-day.times[j-1] != 1:
            return "gap", j
        lo = hi = side*int(q.close[j])
        if touches:
            lo, hi = sorted((side*int(q.low[j]), side*int(q.high[j])))
        down = lo < lower if second else lo <= lower
        up = hi > upper if second else hi >= upper
        if down and up:
            return "ambiguous", j
        if down:
            return ("extend" if second else "breach"), j
        if up:
            return ("recover" if second else "cancel"), j
    if end < len(day.times) and day.times[end]-day.times[end-1] != 1:
        return "gap", end
    return "exit", end


def follow(day, side, j, end, support, resistance):
    """First loss of major support. Then compare recovery with a new adverse extreme."""
    a, b = side*support, side*resistance
    first, i = race(day, side, j, end, a, b)
    result = dict(first=first, i=i)
    if first == "breach":
        q = day.q
        extreme = int(q.low[j:i+1].min() if side > 0 else q.high[j:i+1].max())
        second, h = race(day, side, i, end, side*extreme, a, second=True)
        result.update(extreme=extreme, second=second, h=h)
    return result


def exit_signal(result, mode):
    if result["first"] != "breach":
        return None
    if mode == "breach":
        return result["i"]
    if mode == "extend" and result["second"] == "extend":
        return result["h"]
    return None


def describe(day, big, small, j, end, trade, kind):
    """Descriptive outcomes use the frozen account's actual life, never the planned exit."""
    q, side = day.q, trade[1]
    support, resistance = big[j][1], small[j][1]
    r = follow(day, side, j, end, support, resistance)
    first_touch, _ = race(day, side, j, end, side*support, side*resistance, touches=True)
    row = dict(kind=kind, entry=q.stamps[trade[0]], exit=q.stamps[end], side=side,
               signal=q.stamps[j], price=int(q.close[j]), major=support, minor=resistance,
               first=r["first"], first_at=q.stamps[r["i"]], first_touch=first_touch)
    if r["first"] == "breach":
        i, h = r["i"], r["h"]
        touch, _ = race(day, side, i, end, side*r["extreme"], side*support,
                        second=True, touches=True)
        row.update(extreme=r["extreme"], second=r["second"], second_at=q.stamps[h],
                   breach_close=int(q.close[i]), second_touch=touch, reversal=None)
        for n in range(i, end):
            if day.times[n]-day.times[n-1] != 1:
                break
            if direction(big[n]) == -side:
                row["reversal"] = q.stamps[n]
                break
        for mode in TRIGGERS:
            trigger = exit_signal(r, mode)
            if (trigger is not None and trigger+1 < day.cutoff
                    and day.times[trigger+1]-day.times[trigger] == 1):
                row[mode] = net(cut(trade, trigger+1))
    return row


def verify_retries(day, base, pos, n, raw):
    """After an early exit, observe the original stop on paper before rebuilding each retry."""
    for index in range(n+1, len(base)):
        prior = base[index-1]
        k, side, _, stop = base[index][:4]
        view = prefix(day, k)
        end = prior[4]
        if end >= k-1:
            return False
        start, sign, _, line = prior[:4]
        extreme = (view.q.low[start:k] if sign > 0
                   else view.q.high[start:k]+view.q.spread[start-1:k-1])
        if not (sign*(extreme[end-start]-line) <= 0 and (sign*(extreme[:end-start]-line) > 0).all()):
            return False
        if index == pos+1:
            if not verify_slot(view, prior, raw, k, side, stop):
                return False
        elif next_signal(view, end, 15, "toward") != (k, side):
            return False
    return True


class Study:
    def __init__(self):
        self.major = Major()
        idx = read("quote_index")["days"]
        for d in read("base_recent_scope")["warmup"]:
            self.major.scan(get_day(d, idx))
        self.original = {t["entry"]: t for t in read("base_recent_trades") if t["ounces"] == 20}
        self.reference = read("base_recent_plans")
        self.observed = []
        self.plans = {mode: {} for mode in MODES[1:]}

    def __call__(self, day, base, distance):
        q = day.q
        pos = int(day.times[base[0][0]] < 360)
        start = base[pos][0]-1
        initial = copy(self.major)
        big = self.major.scan(day)
        small = stream(day, start, step(day, start))
        paths = dict.fromkeys(MODES, base)
        counts = Counter()
        for n, trade in enumerate(base[pos:], pos):
            k, side, _, _, end = trade[:5]
            entry = q.stamps[k]
            anchors = conflicts(day, big, small, k, side, end)
            if not anchors:
                continue
            # Only the earliest conflict per trade can arm an order. No re-arming.
            kind, j = min(anchors.items(), key=lambda item: item[1])
            result = follow(day, side, j, end, big[j][1], small[j][1])
            for mode in TRIGGERS:
                trigger = exit_signal(result, mode)
                if trigger is None or paths[mode] is not base:
                    continue
                i = trigger+1
                if i >= day.cutoff or day.times[i]-day.times[trigger] != 1:
                    continue
                view = prefix(day, i)
                slow = copy(initial).scan(view)
                fast = stream(view, start, step(view, start))
                past = conflicts(view, slow, fast, k, side, i)
                if (not past or min(past.values()) != j or slow[j] != big[j] or fast[j] != small[j]
                        or exit_signal(follow(view, side, j, i, slow[j][1], fast[j][1]), mode) != trigger):
                    return None
                closed = cut(trade, i)
                paths[mode] = base[:n]+(closed,)
                self.plans[mode][entry] = dict(kind=kind, signal=q.stamps[trigger],
                                               exit=q.stamps[i], pnl=net(closed))
                # Same exit, single intervention per day. Subsequent signals depend on
                # the unmodified paper stop, never on the early exit or its realized P&L.
                raw = self.reference[day.date]["base"][pos]
                if not verify_retries(day, base, pos, n, raw):
                    return None
                retries = tuple(anchored(day, tr[0], tr[1], tr[3]) for tr in base[n+1:])
                if any(not tr or tr[:6] != old[:6] for tr, old in zip(retries, base[n+1:])):
                    return None
                paper = mode+"_paper"
                paths[paper] = paths[mode]+retries
                self.plans[paper][entry] = dict(self.plans[mode][entry],
                                                retries=[q.stamps[tr[0]] for tr in retries])
                counts[mode] += 1
            # The following join has no effect on any order or account path.
            t = self.original.get(entry)
            if not t:
                continue
            actual_end = q.stamps.index(t["exit"])
            if t["side"] != side or actual_end > end:
                return None
            for group, anchor in anchors.items():
                if anchor >= actual_end:
                    continue
                view = prefix(day, anchor+1)
                if (copy(initial).scan(view)[anchor] != big[anchor]
                        or stream(view, start, step(view, start))[anchor] != small[anchor]):
                    return None
                row = describe(day, big, small, anchor, actual_end, trade, group)
                row.update(original=t["pnl"], selected=group == kind, number=n-pos+1)
                self.observed.append(row)
        primary = dict.fromkeys(MODES, limited(day, base))
        return paths, dict.fromkeys(MODES, {}), primary, {}, counts


def run():
    study = Study()
    name = replay((*PERIOD, 0), study="pivot_race", modes=MODES, builder=study)
    if not name:
        return None
    logs = read(name+"_trades")
    actual, retries = {}, {}
    for mode in MODES[1:]:
        exact = []
        for t in logs[mode]:
            change = study.plans[mode].get(t["entry"])
            if (change and t["ounces"] == 20 and t["exit"] == change["exit"]
                    and t["pnl"] == change["pnl"]):
                exact.append(t["entry"])
        if not exact:
            return None
        actual[mode] = exact
        if mode.endswith("_paper"):
            filled = {t["entry"] for t in logs[mode] if t["ounces"] == 20}
            retries[mode] = [k for entry in exact for k in study.plans[mode][entry]["retries"]
                             if k in filled]
            if not retries[mode]:
                return None
    previous = read("two_directions_recent_0_events")["days"]
    paired = read("two_attribution_recent_0_comparison")["cuts"]
    cohort = {previous[r["date"]]["prior"]["signal"] for r in paired if r["relation"] == 1}
    for r in study.observed:
        r["paired"] = r["kind"] == "fresh" and r["signal"] in cohort
    if sum(r["paired"] for r in study.observed) != len(cohort):
        return None
    for label in ("paired", "entry", "fresh"):
        rows = [r for r in study.observed if (r["paired"] if label == "paired" else r["kind"] == label)]
        print(label, Counter(r["first"] for r in rows),
              Counter(r["second"] for r in rows if "second" in r))
    print("Filled", {m: len(v) for m, v in actual.items()})
    return write(name+"_events", dict(period=PERIOD, observed=study.observed,
                                      plans=study.plans, actual=actual, retries=retries))


if __name__ == "__main__":
    print(run())
