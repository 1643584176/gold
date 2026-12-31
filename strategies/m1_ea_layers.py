"""Target-free groups of simultaneous XAUUSD positions, priced in cents and ounces."""
from dataclasses import dataclass, field

import numpy as np

from .m1_ea_scenarios import trade_for
from .m1_execution import anchored, cut, order, valid


@dataclass(frozen=True)
class Leg:
    i: int
    side: int
    entry: int
    j: int
    raw: int
    weight: int = 1
    tier: int = 0

    def size(self, unit):
        if self.tier:
            return unit*self.tier//6-unit*(self.tier-1)//6
        return unit*self.weight

    def pnl(self, extra):
        return self.side*(self.raw-self.entry)-30-extra


def leg(tr, weight=1, tier=0):
    return Leg(*tr[:3], *tr[4:6], weight, tier)


@dataclass
class Group:
    label: str
    stop: int
    budget: int
    legs: list
    reserve_units: int = 1
    cache: dict = field(default_factory=dict)

    @property
    def start(self):
        return self.legs[0].i

    @property
    def end(self):
        return max(t.j for t in self.legs)

    def exposure(self, unit):
        return [(t, t.size(unit)) for t in self.legs if t.size(unit)]


def single(tr, label):
    return Group(label, tr[3], tr[1]*(tr[2]-tr[3])+30, [leg(tr)])


def grid(day, k, spec, events, center, tight):
    """One fill per progressively deeper crossed level, all stopped at level six."""
    label, side, distance = spec
    width = distance//2
    initial = int(label[-1])
    spread = int(day.q.spread[k-1])
    stop = center-side*6*width+(spread if side < 0 else 0)
    first = anchored(day, k, side, stop)
    if first is None:
        return None
    # Reserve all potential layers at their nominal prices before entering.
    budget = side*(first[2]-stop)+30+sum((6-n)*width+spread+40 for n in range(initial+1, 6))
    result = Group("tight" if tight else "grid", stop, budget, [], 6-initial)
    depth = initial-1
    for i, (tag, s, _) in events.items():
        if i < k:
            continue
        if i > k and (i > result.end or (i == result.end and all(
                t.j < i or t.raw == first[6][i] for t in result.legs))):
            break
        n = int(tag[-1])
        if s != side or n <= depth:
            continue
        tr = first if i == k else anchored(day, i, s, stop)
        if tr is None:
            continue
        depth = n
        peaks = np.maximum.accumulate(tr[7])
        for tier in range(1, 7):
            level = 10*tier if tight else (width*tier+5)//6
            j = i+1+int(peaks.searchsorted(level*20))
            result.legs.append(leg(cut(tr, j) if j <= tr[4] else tr, tier=tier))
    return result


def basket(day, k, spec):
    """Five countertrend sizes, hedge 1 unit at layers two and four, close as one."""
    _, s, distance = spec
    unit = distance//5
    first = order(day, k, s, distance=distance)
    if not valid(first):
        return None
    q = day.q
    spread = int(q.spread[k-1])
    weights = (1, 1, 2, 2, 3)
    # Reserve adverse ladder losses without relying on profits from the hedges.
    reserved = s*(first[2]-first[3])+30+sum(
        w*((5-n)*unit+spread+40) for n, w in enumerate(weights) if n)+2*(spread+40)
    opened = [(k, s, first[2], 1)]
    depth, end, raw = 1, first[4], first[5]
    anchor = int(q.close[k-1])
    for j in range(k, end):
        p, sp = int(q.close[j]), int(q.spread[j])
        value = sum(w*(d*(p+(sp if d < 0 else 0)-entry)-30) for _, d, entry, w in opened)
        if value >= unit//2:
            end, raw = j+1, int(first[6][j+1])
            break
        # Do not initiate a new layer on a stale close. Manage open positions
        # again as soon as quotes resume, including the next available exit.
        if day.times[j+1]-day.times[j] != 1:
            continue
        if depth >= 5 or s*(p-anchor) > -depth*unit:
            continue
        at = j+1
        # A gap past the shared stop liquidates before opening any new leg.
        if at >= day.cutoff or s*(int(first[6][at])-first[3]) <= 0:
            break
        bid = int(q.op[at])
        opened.append((at, s, bid+(sp if s > 0 else 0)+10*s, weights[depth]))
        depth += 1
        if depth in (2, 4):
            opened.append((at, -s, bid+(sp if s < 0 else 0)-10*s, 1))
    spread = int(q.spread[end-1])
    legs = [Leg(i, d, entry, end, raw if s == d else raw+s*spread, w)
            for i, d, entry, w in opened]
    return Group("basket", first[3], reserved, legs, sum(weights)+2)


def build(day, events, kind, center):
    """Only executed groups can occupy a time slot. The account decides which fill."""
    groups = []
    for k, spec in events.items():
        if kind == "trend":
            r = trade_for(day, k, spec)
            g = single(r[0], spec[0]) if r else None
        elif kind == "basket":
            g = basket(day, k, spec)
        else:
            g = grid(day, k, spec, events, center, kind == "tight")
        if g is not None:
            groups.append(g)
    regular = next((g for g in groups if day.times[g.start] >= 360), None)
    return tuple(groups), (regular,) if regular else ()


def flatten(day, positions, at):
    """A close decision liquidates at the following open before pending additions."""
    legs = []
    for t, amount in positions:
        if t.i >= at:
            continue
        if t.j >= at:
            raw = int(day.q.op[at])+(int(day.q.spread[at-1]) if t.side < 0 else 0)
            t = Leg(t.i, t.side, t.entry, at, raw)
        legs.append((t, amount))
    return legs


@dataclass
class Path:
    legs: list
    marks: np.ndarray
    low: np.ndarray
    top: np.ndarray
    prior: np.ndarray
    cash: int
    gross: int
    net: int
    gaps: int
    crossing: int
    def __post_init__(self):
        self.highest = int(self.marks.max(initial=0))
        self.bottom = int(self.low.min())
        self.peak = int(self.top.max())
        self.dd = int((np.maximum.accumulate(self.top)-self.low).max())


def value_path(day, positions, extra):
    """Mark all open legs at the SAME bid and ask. Include pre- and post-fill exposure."""
    q = day.q
    i, end = positions[0][0].i, max(t.j for t, _ in positions)
    n = end-i+1
    # Signed total ounces, basis incl. entry fees, short ounces and total ounces.
    delta = np.zeros((6, n+1), dtype=np.int64)
    intrabar = False
    for t, amount in positions:
        a, b, d = t.i-i, t.j-i, t.side
        row = np.array([d, -d*t.entry-10-extra, int(d < 0), 1])*amount
        delta[:4, a] += row
        delta[:4, b] -= row
        delta[4, b] += t.pnl(extra)*amount
        delta[5, a] += amount
        if t.raw != q.op[t.j]+(q.spread[t.j-1] if d < 0 else 0):
            intrabar = True
    signed, basis, short, volume, paid, _ = np.cumsum(delta[:, :n], axis=1)
    prev = lambda v: np.r_[0, v[:-1]]
    old = prev(paid)
    ask = q.spread[i-1:end]
    idx = slice(i, end+1)
    before = old+prev(basis)+prev(signed)*q.op[idx]-prev(short)*ask
    fixed = paid+basis-short*ask
    upper = np.where(signed >= 0, q.high[idx], q.low[idx])
    lower = np.where(signed >= 0, q.low[idx], q.high[idx])
    top = np.maximum(before, fixed+signed*upper)
    low = np.minimum(before, fixed+signed*lower)
    if intrabar:
        # Last stop can occur after same-open additions. Include their joint exposure.
        last = [(t, a) for t, a in positions if t.j == end and
                t.raw != q.op[end]+(q.spread[end-1] if t.side < 0 else 0)]
        units = sum(t.side*a for t, a in last)
        edge = int(q.high[end] if units >= 0 else q.low[end])
        top[-1] = max(top[-1], int(paid[-1])+sum(
            a*(t.side*(edge+(int(ask[-1]) if t.side < 0 else 0)-t.raw)+20) for t, a in last))
    marks = (paid+basis+signed*q.close[idx]-short*q.spread[idx]-20*volume)[:-1]
    gross = max(int(volume.max()), int(volume[-2] if n > 1 else 0)+int(delta[5,n-1]))
    net = max(int(np.abs(signed).max()), abs(sum(t.side*a for t,a in positions if t.j == end)))
    gap = int(np.count_nonzero(np.diff(day.times[idx]) != 1))
    cross = 0
    if gap and day.times[end] >= 1320:
        from .m1_accounts import local
        if local(q.stamps[i]) != local(q.stamps[end]):
            cross = next(j-i for j in range(i+1, end+1) if local(q.stamps[j]) != local(q.stamps[i]))
    return Path(positions, marks, low, top, old, int(paid[-1]), gross, net, gap, cross)
