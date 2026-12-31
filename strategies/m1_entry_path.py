"""Observation-only M1 entry events independent of account dates and existing orders."""
from collections import Counter
from copy import deepcopy
from dataclasses import dataclass

from .m1_fixed_clock import read, write
from .m1_market import get_day, parse_start, prefix
from .m1_recent import PERIOD
from .m1_recent_quotes import sessions
from .m1_two_directions import Major


@dataclass
class Retest:
    side: int
    level: int
    broken: str
    edge: int
    edge_at: str
    returned: str = ""
    opposite: int = 0
    opposite_at: str = ""
    retested: str = ""

    def observe(self, bid, ask, stamp):
        """Orient the axis so positive is the initial break. Both quotes must clear a line."""
        lo, hi = (bid, ask) if self.side > 0 else (-ask, -bid)
        boundary = self.side*self.level
        if not self.returned:
            if hi > self.edge:
                self.edge, self.edge_at = hi, stamp
            if hi < boundary:
                self.returned = self.opposite_at = stamp
                self.opposite = lo
            return 0
        if not self.retested:
            if lo < self.opposite:
                self.opposite, self.opposite_at = lo, stamp
            if lo <= boundary:
                return 0
            self.retested = stamp
        if lo > self.edge:
            return self.side
        if hi < self.opposite:
            return -self.side
        return 0


class Observer:
    def __init__(self):
        self.major = Major()
        self.pending = None

    def scan(self, day):
        events = []
        q = day.q
        n = min(day.cutoff, len(q.close))
        times = day.times.tolist()
        for j, bid in enumerate(q.close[:n].tolist()):
            if j and times[j]-times[j-1] != 1:
                self.__init__()
            stamp = q.stamps[j]
            ask = bid+int(q.spread[j])
            state = self.major.advance(bid, stamp)
            if state and state[3] == stamp:
                side, _, level, _ = state
                self.pending = Retest(side, level, stamp, ask if side > 0 else -bid, stamp)
                continue
            test = self.pending
            if not test:
                continue
            side = test.observe(bid, ask, stamp)
            if not side:
                continue
            self.pending = None
            if j+1 >= day.cutoff or times[j+1]-times[j] != 1:
                continue
            events.append(dict(broken=test.broken, level=test.level, initial=test.side,
                               edge=test.edge*test.side, edge_at=test.edge_at,
                               returned=test.returned, opposite=test.opposite*test.side,
                               opposite_at=test.opposite_at, retested=test.retested,
                               signal=stamp, bid=bid, ask=ask, side=side, next_index=j+1))
        return events


def first_after(events, start):
    """Use the existing market history, but require a full signal bar after monitoring starts."""
    now = parse_start(start)
    if now:
        return next((row for row in events if parse_start(row["signal"]) >= now), None)
    return None


def run():
    # No reference orders, accounts, existing P&L or future returns enter this scanner.
    idx = read("quote_index")["days"]
    observer = Observer()
    for d in read("base_recent_scope")["warmup"]:
        observer.scan(get_day(d, idx))
    days = sessions()
    if not days:
        return None
    events = []
    for day in days.values():
        initial = deepcopy(observer)
        for row in observer.scan(day):
            i = row["next_index"]
            seen = deepcopy(initial).scan(prefix(day, i))
            if not seen or seen[-1] != row:
                return None
            # The pending open is looked up only after reproducing the closed-bar signal.
            q = day.q
            events.append(dict(row, next_open=q.stamps[i], open_bid=int(q.op[i]),
                               open_ask=int(q.op[i])+int(q.spread[i-1])))
    print("Signals", len(events), Counter((r["initial"], r["side"]) for r in events))
    return write("entry_path_recent", dict(period=PERIOD, events=events))


if __name__ == "__main__":
    print(run())
