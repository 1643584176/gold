"""Independent entry study. Freeze all timestamps before measuring subsequent moves."""
from collections import Counter
from copy import deepcopy
from dataclasses import dataclass

import numpy as np

from .m1_entry_path import Observer, Retest
from .m1_fixed_clock import read, write
from .m1_market import get_day, parse_start, prefix
from .m1_recent import PERIOD
from .m1_recent_quotes import sessions
from .m1_two_directions import Major, step


def levels(row):
    """Orient prices along the signal so an advance is positive for both sides."""
    side = row["side"]
    a, b = side*row["edge"], side*row["opposite"]
    return max(a, b), min(a, b)


@dataclass
class Return:
    line: int
    far: int
    start: str = ""
    floor: int = 0
    push: str = ""
    peak: int = 0
    pull: str = ""

    def update(self, low, high, stamp):
        # Require the full quote to cross a line. A fresh push must make a higher low.
        if high < self.far:
            return "invalid"
        if not self.start:
            if high < self.line:
                self.start, self.floor = stamp, low
        elif not self.push:
            if low > self.line:
                self.push, self.peak = stamp, high
            else:
                self.floor = min(self.floor, low)
        elif low <= self.floor:
            return "failed"
        elif not self.pull:
            if high < self.line:
                self.pull = stamp
            else:
                self.peak = max(self.peak, high)
        elif low > self.peak:
            return "signal"
        return None


def follow(day, row, until):
    """Watch only the first complete attempt after the original event in this session."""
    q, side = day.q, row["side"]
    test = Return(*levels(row))
    end = min(day.cutoff, len(q.close), until)
    for j in range(row["next_index"], end):
        if day.times[j]-day.times[j-1] != 1:
            return "gap", None
        bid = int(q.close[j])
        ask = bid+int(q.spread[j])
        lo, hi = (bid, ask) if side > 0 else (-ask, -bid)
        status = test.update(lo, hi, q.stamps[j])
        if status == "signal":
            if j+1 >= day.cutoff or day.times[j+1]-day.times[j] != 1:
                return "no_open", None
            return status, dict(kind="late", parent=row["signal"], side=side,
                                start=test.start, floor=side*test.floor, push=test.push,
                                peak=side*test.peak, pull=test.pull, signal=q.stamps[j],
                                next_index=j+1, invalid=side*test.floor)
        if status:
            return status, None
    return ("superseded" if until < day.cutoff else "close"), None


def collect():
    original = read("entry_path_recent")
    if tuple(original["period"]) != PERIOD:
        return None
    idx = read("quote_index")["days"]
    observer = Observer()
    for d in read("base_recent_scope")["warmup"]:
        observer.scan(get_day(d, idx))
    daily, rebuilt, reasons = {}, [], Counter()
    days = sessions()
    if not days:
        return None
    for d, day in days.items():
        prior = deepcopy(observer)
        q = day.q
        parents = observer.scan(day)
        out = []
        for n, r in enumerate(parents):
            i = r["next_index"]
            known = deepcopy(prior).scan(prefix(day, i))
            if not known or known[-1] != r:
                return None
            rebuilt.append(dict(r, next_open=q.stamps[i], open_bid=int(q.op[i]),
                                open_ask=int(q.op[i])+int(q.spread[i-1])))
            end = parents[n+1]["next_index"]-1 if n+1 < len(parents) else day.cutoff
            status, later = follow(day, r, end)
            reasons[status] += 1
            out.append(dict(kind="first", signal=r["signal"], next_index=i, side=r["side"],
                            invalid=r["side"]*levels(r)[1], start=r["signal"]))
            if later:
                view = prefix(day, later["next_index"])
                past = deepcopy(prior).scan(view)
                if (not past or past[-1] != r or follow(view, past[-1], view.cutoff)[1] != later):
                    return None
                out.append(later)
        daily[d] = out
    if rebuilt != original["events"]:
        return None
    return days, daily, reasons


def passage(day, row, mult=1, *, costs=False):
    """Compare equidistant mid-price or net marks on closes. Neither is an exit order."""
    q, k, side = day.q, row["next_index"], row["side"]
    unit = step(day, k-1)*mult
    mid2 = 2*int(q.op[k])+int(q.spread[k-1])
    entry = int(q.op[k])+(int(q.spread[k-1]) if side > 0 else 0)
    for j in range(k, day.cutoff):
        if day.times[j]-day.times[j-1] != 1:
            return "gap", q.stamps[j]
        delta = side*(2*int(q.close[j])+int(q.spread[j])-mid2)
        if costs:
            mark = int(q.close[j])+(int(q.spread[j]) if side < 0 else 0)
            # Two 10-cent slips plus 20 cents commission per ounce.
            delta = 2*(side*(mark-entry)-40)
        if abs(delta) >= 2*unit:
            return ("same" if delta > 0 else "against"), q.stamps[j]
    return "close", q.stamps[day.cutoff]


def on_join(events, stamp):
    """A late setup needs the whole new return, advance and retest after joining."""
    start = parse_start(stamp)
    if start is not None:
        return next((r for r in events if parse_start(r["start"]) >= start), None)
    return None


def availability(day, events):
    """For every tradable minute, find the first observable trigger before liquidation."""
    n = day.cutoff
    old = np.full(n, n, dtype=int)
    new = np.full(n, n, dtype=int)
    for r in reversed(events):
        j = r["next_index"]-1
        if r["kind"] == "first":
            old[:j+1] = j
            new[:j+1] = j
        else:
            start = day.q.stamps.index(r["start"])
            new[:start+1] = j
    return dict(starts=n, original=int((old < n).sum()), any=int((new < n).sum()),
                sooner=int((new < old).sum()))


def audit_stages(days):
    """Keep cancelled observations as well as successful triggers. No fills are generated."""
    idx = read("quote_index")["days"]
    warm = [get_day(d, idx) for d in read("base_recent_scope")["warmup"]]
    out = {}
    major = Major()
    pending = None
    for day in [*warm, *days.values()]:
        q = day.q
        states = major.scan(day)
        for j, state in enumerate(states):
            stamp = q.stamps[j]
            bid, ask = int(q.close[j]), int(q.close[j])+int(q.spread[j])
            if j and day.times[j]-day.times[j-1] != 1:
                if pending:
                    out[pending.broken]["end"] = "gap"
                pending = None
            if state and state[3] == stamp:
                if pending:
                    out[pending.broken]["end"] = "replaced"
                side, _, level, _ = state
                pending = Retest(side, level, stamp, ask if side > 0 else -bid, stamp)
                out[stamp] = dict(side=side, level=level, end="pending")
            elif pending:
                signal = pending.observe(bid, ask, stamp)
                r = out[pending.broken]
                if pending.returned:
                    r["returned"] = pending.returned
                if pending.retested:
                    r["retested"] = pending.retested
                if signal:
                    if j+1 < day.cutoff and day.times[j+1]-day.times[j] == 1:
                        r.update(end="trigger", signal=stamp, direction=signal)
                    else:
                        r["end"] = "no_open"
                    pending = None
    return out


def run():
    data = collect()
    if not data:
        return None
    days, daily, reasons = data
    stages = audit_stages(days)
    expected = [(r["signal"], r["direction"]) for r in stages.values()
                if "signal" in r and r["signal"][:10] in days]
    if expected != [(r["signal"], r["side"]) for seq in daily.values() for r in seq
                    if r["kind"] == "first"]:
        return None
    results, coverage = [], Counter()
    for d, events in daily.items():
        day = days[d]
        coverage.update(availability(day, events))
        for row in events:
            i, q = row["next_index"], day.q
            outcome, at = passage(day, row)
            wider, _ = passage(day, row, 2)
            net_mark, net_at = passage(day, row, costs=True)
            results.append(dict(row, open=q.stamps[i], bid=int(q.op[i]),
                                ask=int(q.op[i])+int(q.spread[i-1]), unit=step(day, i-1),
                                outcome=outcome, at=at, wider=wider, net_mark=net_mark, net_at=net_at))
    for kind in ("first", "late"):
        group = [r for r in results if r["kind"] == kind]
        print(kind, len(group), Counter(r["outcome"] for r in group),
              Counter(r["wider"] for r in group), Counter(r["net_mark"] for r in group))
    print(reasons, coverage)
    return write("entry_retest_recent", dict(period=PERIOD, signals=daily, outcomes=results,
                                              reasons=reasons, coverage=coverage, stages=stages))


if __name__ == "__main__":
    print(run())
