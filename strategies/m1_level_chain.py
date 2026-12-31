"""One continuous price stream. Compare clearing another pivot with reclaiming an old one."""
from bisect import insort
from collections import Counter
from copy import deepcopy

from .m1_entry_retest import passage
from .m1_execution import stop_distance
from .m1_fixed_clock import read, write
from .m1_market import get_day, prefix
from .m1_recent import PERIOD
from .m1_recent_quotes import sessions
from .m1_two_directions import Major, direction, step


class Levels:
    """Each pivot becomes eligible after its confirming move. Consume it on first passage."""
    def __init__(self):
        self.major = Major()
        self.high = self.low = None
        self.leg = 0
        self.unseen = {1: [], -1: []}
        self.reference = None
        self.returned = None
        self.repeated = False

    def pivot(self, bid, spread, stamp):
        width = max(3*spread, (stop_distance(bid)+3)//4)
        point = bid, spread, stamp, width
        if self.high is None or bid > self.high[0]:
            self.high = point
        if self.low is None or bid < self.low[0]:
            self.low = point
        if self.leg != 1 and bid-self.low[0] >= self.low[3]:
            value, _, at, _ = self.low
            self.leg, self.high = 1, point
            insort(self.unseen[-1], (value, at, stamp))
        elif self.leg != -1 and self.high[0]-bid >= self.high[3]:
            value, fee, at, _ = self.high
            self.leg, self.low = -1, point
            insort(self.unseen[1], (-value-fee, at, stamp))

    def advance(self, bid, spread, stamp):
        big = direction(self.major.advance(bid, stamp))
        self.pivot(bid, spread, stamp)
        ask, ref = bid+spread, self.reference
        # The last pop is the furthest level passed on this close. Never count
        # crossing several in one bar as successive confirmations.
        hits = []
        for side, quote in ((1, bid), (-1, -ask)):
            stack = self.unseen[side]
            while stack and quote > -stack[-1][0]:
                level, at, known = stack.pop()
                hits.append((side, -side*level, at, known))
        prior = None if ref is None else ref[1]
        prior_at = None if ref is None else ref[2]
        back = self.returned
        if hits:
            side, line, at, known = hits[-1]
            if ref and side == ref[0] and line == prior:
                if not back or self.repeated:
                    return None
                self.repeated = True
                kind = "repeat"
            else:
                kind = "advance" if ref and side == ref[0] and side*(line-prior) > 0 else "first"
                self.reference = side, line, stamp, at, known
                self.returned = None
                self.repeated = False
        elif ref and not self.repeated:
            side, line, _, at, known = ref
            if not back:
                if (ask < line if side > 0 else bid > line):
                    self.returned = stamp
                return None
            if not (bid > line if side > 0 else ask < line):
                return None
            self.repeated, kind = True, "repeat"
        else:
            return None
        return dict(kind=kind, side=side, level=line, pivot=at, confirmed=known,
                    prior=prior, prior_at=prior_at, returned=back, major=big, crossed=len(hits),
                    start=stamp, signal=stamp, bid=bid, ask=ask)

    def scan(self, day, start=0):
        rows = []
        n = min(day.cutoff, len(day.q.close))
        clock = day.times[start:n+1].tolist()
        prices = day.q.close[start:n].tolist()
        spreads = day.q.spread[start:n].tolist()
        for off, bid in enumerate(prices):
            j = start+off
            if j and clock[off]-(clock[off-1] if off else int(day.times[j-1])) != 1:
                self.__init__()
            record = self.advance(bid, spreads[off], day.q.stamps[j])
            if record and j+1 < day.cutoff and clock[off+1]-clock[off] == 1:
                rows.append(dict(record, next_index=j+1))
        return rows


def collect(days, factory=Levels):
    engine = factory()
    idx = read("quote_index")["days"]
    for d in read("base_recent_scope")["warmup"]:
        engine.scan(get_day(d, idx))
    daily = {}
    for d, day in days.items():
        check = deepcopy(engine)
        events = engine.scan(day)
        # Step a second reader only as far as each signal. It cannot see any
        # quote from the pending fill onward. Compare the entire event record.
        start = 0
        for row in events:
            k = row["next_index"]
            if check.scan(prefix(day, k), start) != [row]:
                return None
            start = k
        if check.scan(day, start):
            return None
        daily[d] = events
    return daily


def describe(day, row):
    k = row["next_index"]
    q = day.q
    result = dict(row, open=q.stamps[k], open_bid=int(q.op[k]),
                  open_ask=int(q.op[k])+int(q.spread[k-1]), unit=step(day, k-1))
    for name, scale, costs in (("raw", 1, False), ("net", 1, True), ("wide", 2, True)):
        status, stamp = passage(day, row, scale, costs=costs)
        result[name] = status
        result[name+"_at"] = stamp
    return result


def run():
    days = sessions()
    if not days:
        return None
    daily = collect(days)
    if not daily:
        return None
    # Freeze the stream separately. Outcomes have no path into the planner.
    write("level_chain_recent_signals", dict(period=PERIOD, days=daily))
    events = [describe(days[d], r) for d, rows in daily.items() for r in rows]
    for kind in ("first", "advance", "repeat"):
        group = [r for r in events if r["kind"] == kind]
        print(kind, len(group), Counter(r["raw"] for r in group),
              Counter(r["net"] for r in group), Counter(r["wide"] for r in group))
    return write("level_chain_recent_observations", dict(period=PERIOD, events=events))


if __name__ == "__main__":
    print(run())
