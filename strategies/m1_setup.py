"""Price-based setups used by the frozen baseline, in chronological signal order."""
from collections import deque
from datetime import date, timedelta
from typing import NamedTuple

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

from .m1_market import prefix
from .m1_execution import cut, net, order, stop_distance, valid


START = 360


END = 900


class History:
    def __init__(self):
        self.daily = []
        self.weeks = {}
        self.months = {}

    def close(self, stamp, opening, closing):
        self.daily.append((stamp, int(opening), int(closing)))
        for groups, key in ((self.weeks, stamp-timedelta(days=stamp.weekday())),
                            (self.months, stamp.replace(day=1))):
            groups[key] = groups.get(key, (int(opening),))[0], int(closing)

    def snapshot(self, stamp, opening, price):
        week = stamp-timedelta(days=stamp.weekday())
        month = stamp.replace(day=1)
        def move(pair):
            return pair[1]-pair[0] if pair else 0
        w, m = self.weeks.get(week), self.months.get(month)
        return dict(prev_day=move(self.daily[-1][1:]), prev_week=move(self.weeks.get(week-timedelta(days=7))),
                    prev_month=move(self.months.get((month-timedelta(days=1)).replace(day=1))),
                    wtd=price-(w[0] if w else opening), mtd=price-(m[0] if m else opening),
                    last3=self.daily[-1][2]-self.daily[-3][1], last5=self.daily[-1][2]-self.daily[-5][1],
                    week_before=move(w), month_before=move(m), today=price-opening)


def context(history, day, i):
    return history.snapshot(date.fromisoformat(day.date), int(day.q.op[0]), int(day.q.close[i-1]))


def direction(day, k, side, *, start=360, end=540, after=720):
    """Only the completed morning range and the signal close can change direction."""
    t = day.times
    if t[k] < after or t[k] < end or k == 0 or t[k]-t[k-1] != 1:
        return side
    a, b = t[:k].searchsorted([start, end])
    if b-a != end-start or b == a or t[a] != start or t[b-1] != end-1:
        return side
    q = day.q
    twice_mid = int(q.high[a:b].max())+int(q.low[a:b].min())
    delta = 2*int(q.close[k-1])-twice_mid
    return (1 if delta > 0 else -1) if delta else side


def signals(day):
    """All valid fill minutes; values at index k depend only on bars before k."""
    q, t = day.q, day.times
    drift, short, control = (np.zeros(day.cutoff, dtype=np.int8) for _ in range(3))
    k = np.arange(120, day.cutoff)
    end = q.close[k-1]
    parts = np.column_stack((q.op[k-120], q.close[k-91], q.close[k-61], q.close[k-31], end))
    moves = np.diff(parts, axis=1)
    net = end-q.op[k-120]
    valid = (t[k]-t[k-120] == 120) & (2*abs(net) >= np.minimum(8000, (end+199)//200))
    agree = (moves*np.sign(net)[:, None] > 0).sum(axis=1)
    drift[k[valid & (agree >= 3)]] = np.sign(net[valid & (agree >= 3)])
    control[k[valid & (agree == 2)]] = np.sign(net[valid & (agree == 2)])
    if day.cutoff > 6:
        k = np.arange(6, day.cutoff)
        hi = sliding_window_view(q.high[:day.cutoff-2], 5).max(axis=1)
        lo = sliding_window_view(q.low[:day.cutoff-2], 5).min(axis=1)
        short[k] = np.where(t[k]-t[k-6] == 6,
                            (q.close[k-1] > hi).astype(int)-(q.close[k-1] < lo), 0)
    return drift, short, control


def describe(day, p, k):
    """Recompute A without the latest move, and with the current price held flat for five minutes."""
    q = day.q
    d = int(p[k])
    price = int(q.close[k-1])
    carry = p[k-1] == d
    rolling = direction_at(q, k, int(q.close[k-2])) == d
    repeats = bool(np.any(p[k-30:k] == d))
    origin = "carry" if carry else "rolling" if rolling else "price"
    history = "carry" if carry else "repeat" if repeats else "new"
    idle = d*(price-int(q.close[k-2])) <= 0
    edge = max(q.high[k-6:k-1]) if d > 0 else min(q.low[k-6:k-1])
    chase = d*(price-int(edge)) > 0
    expires = direction_at(q, k+5, price) != d
    flags = {origin, history}
    if idle:
        flags.add("flat_or_against")
    if chase:
        flags.add("chase")
    if expires:
        flags.add("expires")
        if idle:
            flags.add("expires_idle")
        if chase:
            flags.add("expires_chase")
    if origin == "rolling" and idle:
        flags.add("rolling_idle")
    if origin == "price" and chase:
        flags.add("price_chase")
    return origin, history, flags


def candidates(day, p):
    """Treat a live signal at 06:00 as one carry. Never re-arm within that episode."""
    for k in np.flatnonzero((p != 0) & (day.times[:len(p)] >= START) & (day.times[:len(p)] <= END)):
        if day.times[k] == START or p[k-1] != p[k]:
            yield int(k), int(p[k]), describe(day, p, k)


def direction_at(q, k, price):
    """Evaluate the rolling test at a supplied final close. All other anchors are historical."""
    a, b, c, e = map(int, (q.op[k-120], q.close[k-91], q.close[k-61], q.close[k-31]))
    delta = int(price)-a
    if 2*abs(delta) < stop_distance(price):
        return 0
    d = 1 if delta > 0 else -1
    votes = sum(d*x > 0 for x in (b-a, c-b, e-c, int(price)-e))
    return d if votes >= 3 else 0


def fallback(day, b):
    where = np.flatnonzero((b != 0) & (day.times[:len(b)] >= END))
    if where.size:
        j = int(where[0])
        return j, int(b[j]), "range"
    return None


def pick(day, p, b, mode):
    for k, d, (origin, _, flags) in candidates(day, p):
        if mode == "fresh_pullback" and (origin == "carry" or "chase" in flags):
            continue
        if mode == "fresh_viable" and (origin == "carry" or "expires_idle" in flags):
            continue
        if mode.startswith("skip_") and mode[5:] in flags:
            continue
        return k, d, origin
    return fallback(day, b)


def signal(day):
    """Use the first fresh move or a later five-bar break, always at the next minute."""
    p, b, _ = signals(day)
    return with_sparse(day, pick(day, p, b, "fresh_viable"))


def with_sparse(day, found):
    """Compare the scheduled fallback to the first admissible signal in time order."""
    t, q = day.times, day.q
    # Thin sessions may never show a continuous five-bar break. Use a
    # completed price move if less than half the last two hours quoted, or
    # if the late window has begun but the prior two hours contain holes.
    limit = found[0] if found else day.cutoff
    first = max(2, int(t.searchsorted(720)))
    if first >= limit:
        return found
    idx = np.arange(first, limit)
    count = idx - t[:limit].searchsorted(t[idx]-120)
    thin = (count < 60) | ((t[idx] >= 900) & (count < 120)) | (t[idx] >= 915)
    for k in idx[thin & (t[idx]-t[idx-1] == 1)]:
        change = int(q.close[k-1])-int(q.op[k-1])
        if not change:
            change = int(q.close[k-1])-int(q.close[max(0, k-6)])
        if change:
            return int(k), 1 if change > 0 else -1, "sparse"
    return found


def observation(day, history):
    ref = signal(day)
    if not ref:
        return None
    k, d, source = ref
    price = int(day.q.close[k-1])
    aligned = d*(price-int(day.q.op[0])) >= 0
    key = ("momentum" if source in ("price", "rolling") else source, d, bool(aligned))
    # Frozen comparison only. The learner never reads its outcomes.
    old = d
    if source not in ("range", "sparse") and d > 0 and len(history.daily) >= 3:
        ctx = context(history, day, k)
        if max(ctx["prev_month"], ctx["month_before"], ctx["last3"]) < 0:
            old = -1
    old = direction(day, k, old)
    return k, d, source, key, "follow" if old == d else "fade"


def box(day, j, n):
    """Ignore the stop candle. Build a fresh fixed box and wait for a close beyond it."""
    q, t = day.q, day.times
    start = j+1
    end = start+n
    if end+1 >= day.cutoff or t[end]-t[j] != n+1:
        return None
    high, low = int(max(q.high[start:end])), int(min(q.low[start:end]))
    closes = q.close[end:day.cutoff-1]
    hit = np.flatnonzero((closes > high) | (closes < low))
    if not hit.size:
        return None
    i = end+int(hit[0])+1
    if t[i]-t[j] != i-j:
        return None
    return i, 1 if q.close[i-1] > high else -1


def contiguous(day, start, i):
    return i < day.cutoff and i > start and day.times[i]-day.times[start] == i-start


def warnings(day, k, d):
    """Mirror shorts. Do not inspect any price in the entry minute or later."""
    if k < 120 or np.any(np.diff(day.times[k-120:k+1]) != 1):
        return None
    q = day.q
    high = d*(q.high if d > 0 else q.low)[k-120:k]
    previous, recent = int(max(high[:-15])), int(max(high[-15:]))
    price = d*int(q.close[k-1])
    distance = stop_distance(q.close[k-1])
    return dict(failed=recent > previous >= price,
                near=0 <= 10*(previous-price) <= distance,
                giveback=4*(recent-price) >= distance,
                sprint=4*(price-d*int(q.op[k-5])) >= distance)


def retest(day, j, event, side):
    """The first unbroken return inside the box, from the fourth to fifteenth bar."""
    i = event[0]
    high, low = max(day.q.high[j+1:j+31]), min(day.q.low[j+1:j+31])
    inside = False
    for n in range(1, 16):
        if not contiguous(day, j, i+n):
            break
        if low <= day.q.close[i+n-1] <= high:
            inside = True
            if n >= 4:
                return i+n, side
        elif inside:
            break
    return None


def executable(day, slots):
    """Use only the opening quote for the same pre-stop check as apply()."""
    trades = {slot: order(day, *slot) for slot in set(slots.values()) if slot}
    rejected = {}
    valid = slots.copy()
    for mode, slot in slots.items():
        if slot is None:
            continue
        i, side = slot
        trade = trades[slot]
        if side*(int(trade[6][i])-trade[3]) <= 0:
            rejected[mode] = slot
            valid[mode] = None
    return valid, {m: trades[s] for m, s in valid.items() if s}, rejected


def original(day, k, d, candidate):
    first = order(day, k, d)
    j = first[4]
    event = box(day, j, 30) if j < day.cutoff else None
    slot = (event[0], d) if event else None
    if candidate and event and (warnings(day, k, d) or {}).get("sprint"):
        slot = retest(day, j, event, d)
    _, seconds, _ = executable(day, {"second": slot})
    return first, seconds.get("second")


def next_signal(day, end, width, mode):
    """Ignore the exit candle. Rebuild a fixed box from subsequent complete bars."""
    q, t = day.q, day.times
    start, begin = end+1, end+1+width
    if begin+1 >= day.cutoff or t[begin]-t[end] != width+1:
        return None
    hi, lo = int(q.high[start:begin].max()), int(q.low[start:begin].min())
    j = np.arange(begin, day.cutoff-1)
    price = q.close[j]
    side = (price > hi).astype(int)-(price < lo).astype(int)
    toward = side*(price-int(q.op[0])) < 0
    if mode in ("wait", "rotate", "bank"):
        side[~toward] = 0
    hits = np.flatnonzero(side)
    if not hits.size:
        return None
    n = int(hits[0])
    k, d = int(j[n])+1, int(side[n])
    if t[k]-t[end] != k-end or (q.low[k-1] < lo if d > 0 else q.high[k-1] > hi):
        return None
    if (mode == "toward" and not toward[n]) or (mode == "away" and toward[n]):
        return None
    return k, d


def take_profit(day, k, d, entry, end, mode):
    """Exit a profitable extra leg on a close through the open or at 1R."""
    if mode not in ("rotate", "bank"):
        return None
    q, t = day.q, day.times
    end = min(day.cutoff-1, end)
    if end <= k:
        return None
    j = np.arange(k, end)
    mark = q.close[j] if d > 0 else q.close[j]+q.spread[j]
    after_cost = d*(mark-entry)-30
    target = (d*(q.close[j]-int(q.op[0])) >= 0 if mode == "rotate"
              else after_cost >= stop_distance(q.close[k-1]))
    hits = np.flatnonzero(target & (after_cost > 0) & (t[j+1]-t[j] == 1))
    return k+int(hits[0])+1 if hits.size else None


def extend(day, pair, mode, width=15):
    if pair[1] is None or pair[1][4] >= day.cutoff:
        return pair
    signal = {"winners": "bank", "third": "toward"}.get(mode, mode)
    trades = pair
    while trades[-1][4] < day.cutoff:
        end = trades[-1][4]
        slot = next_signal(day, end, width, signal)
        if slot is None:
            break
        k, d = slot
        if next_signal(prefix(day, k), end, width, signal) != slot:
            return None
        tr = order(day, k, d)
        if not valid(tr):
            break
        close = take_profit(day, k, d, tr[2], tr[4], signal)
        if close is not None:
            if take_profit(prefix(day, close), k, d, tr[2], close, signal) != close:
                return None
            tr = cut(tr, close)
        trades += (tr,)
        if mode == "third" or (mode == "winners" and (close is None or net(tr) <= 0)):
            break
    return trades


def replace(day, early, i, d):
    """One initial fill followed by the same stop, re-entry and third-leg rules."""
    pair = original(day, i, d, True)
    if not valid(pair[0]):
        return ()
    main = extend(day, pair, "third")
    if main is None:
        return None
    return (early, *main) if early is not None else main


MODES = ("base", "third", "always", "recent", "trimmed", "combined", "simplified")


def impulse(day, prior):
    """First completed bar at least one stop distance from the previous close."""
    if prior is None:
        return None
    t = day.times
    j = np.arange(max(1, int(t.searchsorted(60))), min(int(t.searchsorted(316)), day.cutoff)-1)
    delta = day.q.close[j]-prior
    hits = np.flatnonzero((np.abs(delta) >= stop_distance(prior)) & (t[j+1]-t[j] == 1))
    if hits.size:
        n = int(hits[0])
        return int(j[n])+1, int(np.sign(delta[n]))
    return None


def permitted(history, trim):
    if not history or len(history) < history.maxlen:
        return False
    return sum(history) > (max(history) if trim else 0)


class Morning:
    """Update the paper record after today's decision, including days we sit out."""

    def __init__(self, window=20):
        self.history = deque(maxlen=window)
        self.previous = None
        self.log = []

    def __call__(self, day, pair):
        choices = self.plan(day, pair)
        self.previous = int(day.q.close[-1])
        return choices

    def plan(self, day, pair):
        third = extend(day, pair, "third")
        if third is None:
            return None
        out = dict.fromkeys(MODES, pair)
        out["third"] = out["combined"] = out["simplified"] = third
        prior = self.previous
        slot = impulse(day, prior)
        if slot is None:
            return out
        i, d = slot
        if impulse(prefix(day, i), prior) != slot:
            return None
        early = order(day, i, d)
        if not valid(early):
            return out
        close = min(day.cutoff, int(day.times.searchsorted(345)))
        if early[4] >= close:
            early = cut(early, close)
        recent, trimmed = permitted(self.history, False), permitted(self.history, True)
        extra = (early, *pair) if early[4] < pair[0][0] else (early,)
        out["always"] = extra
        if recent:
            out["recent"] = extra
            # Use the entire trailing sample, including its largest winner.
            out["simplified"] = (early, *third) if early[4] < pair[0][0] else (early,)
        if trimmed:
            out["trimmed"] = extra
            out["combined"] = out["simplified"]
        pnl = int(net(early))
        self.log.append((day.date, day.q.stamps[i], d, day.q.stamps[early[4]], pnl, recent, trimmed))
        self.history.append(pnl)
        return out


def swing_levels(day, bps, start=360, *, steps=None):
    """A pivot becomes usable only after a close retreats by the required distance.

    Use the high or low of the completed leg, with reversal size in basis points
    and a floor of three spreads. Previously breached pivots cannot be reused.
    """
    q, t = day.q, day.times
    high, low, close, spread = (x.tolist() for x in (q.high, q.low, q.close, q.spread))
    clock = t.tolist()
    top = bottom = None
    direction = 0
    for j in range(day.cutoff-1):
        h, l, p = high[j], low[j], close[j]
        if j == 0 or clock[j]-clock[j-1] != 1:
            top = bottom = None
            hi, lo, direction = h, l, 0
        up, down = top is not None and h > top, bottom is not None and l < bottom
        if clock[j] >= start and top is not None and bottom is not None and (up or down):
            if up and down:
                return None
            return (j, 1, top, bottom) if up else (j, -1, bottom, top)
        if up:
            top = None
        if down:
            bottom = None
        hi, lo = max(hi, h), min(lo, l)
        size = (p*bps+9999)//10000 if steps is None else steps[j]
        step = max(3*spread[j], size)
        rising, falling = p-lo >= step, hi-p >= step
        if direction == 0 and rising and falling:
            # An ambiguous first bar supplies no ordering of its extremes.
            hi = lo = p
        elif direction <= 0 and rising:
            bottom, direction, hi = lo, 1, p
        elif direction >= 0 and falling:
            top, direction, lo = hi, -1, p
    return None


TIMES = ("recover", "half", "escape", "dip", "break", "hold")


PULLBACK = ("dip", "above", "below", "crest", "above_crest", "below_crest")


def cash(trades):
    return int(sum(net(t) for t in trades if t is not None))


def entries(day, bps, side=1, *, detail=False):
    """A side of +1 buys after a low sweep. Mirror every price test for shorts."""
    levels = swing_levels(day, bps)
    if levels is None or levels[1] != -side:
        return {}
    touch, _, edge, far = levels
    edge, far = side*edge, side*far
    q, t = day.q, day.times
    out = {}
    back = dip = None
    trough = top = None
    for j in range(touch, day.cutoff-1):
        if t[j+1]-t[touch] != j+1-touch:
            break
        p = side*int(q.close[j])
        lo = side*int(q.low[j] if side > 0 else q.high[j])
        hi = side*int(q.high[j] if side > 0 else q.low[j])
        if back is None:
            if hi > far:
                break
            if not edge < p < far:
                continue
            back, ceiling = j, hi
            top, first_close = hi, p
            out["recover"] = j+1
        elif "break" in out:
            if p <= far or lo <= edge:
                break
            if lo <= far:
                out["hold"] = j+1
                break
            continue
        elif lo < edge:
            break
        if 2*p >= edge+far:
            out.setdefault("half", j+1)
        if p > ceiling:
            out.setdefault("escape", j+1)
        if j > back:
            if dip is None:
                top = max(top, hi)
                if p < side*int(q.close[j-1]):
                    dip, trough = hi, lo
            else:
                trough = min(trough, lo)
                zone = "above" if trough >= first_close else "below"
                if p > dip and "dip" not in out:
                    out["dip"] = j+1
                    if detail:
                        out[zone] = j+1
                if detail and p > top and "crest" not in out:
                    out["crest"] = j+1
                    out[zone+"_crest"] = j+1
        if p > far:
            out["break"] = j+1
    return out


class Timing:
    def __init__(self, bps, side, detail=False):
        self.detail = detail
        self.rules = PULLBACK if detail else TIMES
        self.bps, self.side = bps, side
        self.morning = Morning()
        self.log = []

    def __call__(self, day, pair):
        plans = self.morning(day, pair)
        if not plans:
            return None
        base = plans["simplified"]
        early = base[0] if base is not plans["third"] else None
        out = dict.fromkeys(("base", *self.rules), base)
        k, d = pair[0][:2]
        slots = entries(prefix(day, k), self.bps, self.side, detail=self.detail)
        if not slots:
            return out
        checked, cache, fills = {}, {(k, d): base}, {}
        for name, i in slots.items():
            if name not in self.rules:
                continue
            if early is not None and early[4] >= i:
                continue
            if i not in checked:
                checked[i] = entries(prefix(day, i), self.bps, self.side, detail=self.detail)
            if checked[i].get(name) != i:
                return None
            key = i, self.side
            if key not in cache:
                cache[key] = replace(day, early, *key)
            chosen = cache[key]
            if chosen is None or (not chosen and i == k):
                return None
            if not chosen:
                continue
            out[name] = chosen
            main = chosen[int(early is not None):]
            fills[name] = (i, int(main[0][2]), int(net(main[0])), cash(main), day.q.stamps[i])
        self.log.append((day.date, k, d, cash(plans["third"]), fills))
        return out


class Setup(NamedTuple):
    k: int
    side: int
    stage: str
    shape: str
    pivots: tuple
    first: int
    second: int
    level: int


def swings(day, fraction=8, *, failures=False):
    """Alternate close extrema separated by at least one step, resetting at gaps."""
    q, t = day.q, day.times.tolist()
    prices = q.close.tolist()
    spreads = q.spread.tolist()
    pending = crossed = None
    for j in range(min(len(prices), day.cutoff-1)):
        p = prices[j]
        if not j or t[j]-t[j-1] != 1:
            step = max(3*spreads[j], (stop_distance(p)+fraction-1)//fraction)
            high = low = j
            trend = 0
            pending = crossed = None
            pivots = []
            continue
        if trend >= 0 and p >= prices[high]:
            high = j
        if trend <= 0 and p <= prices[low]:
            low = j
        if trend <= 0 and p-prices[low] >= step:
            turn, trend, high = low, 1, j
        elif trend >= 0 and prices[high]-p >= step:
            turn, trend, low = high, -1, j
        else:
            turn = None
        if failures and crossed and crossed.side*(p-crossed.level) < 0:
            if t[j+1]-t[j] == 1:
                yield crossed._replace(k=j+1, side=-crossed.side, stage="back")
            crossed = None
        if turn is not None:
            if failures and pending and t[j+1]-t[j] == 1:
                yield pending._replace(k=j+1, side=trend, stage="stall")
            crossed = None
            pending = None
            pivots.append(turn)
            if len(pivots) >= 4:
                points = tuple(pivots[-4:])
                a, b, c, e = (trend*prices[i] for i in points)
                first, second = a-b, c-e
                if e > b and second < first:
                    shape = "step" if c > a else "coil"
                elif e > b:
                    shape = "higher"
                else:
                    shape = "other"
                pending = Setup(j+1, trend, "bounce", shape, points, first, second, trend*max(a, c))
                if t[j+1]-t[j] == 1:
                    yield pending
        if pending and trend*(p-pending.level) > 0:
            crossed = pending
            if t[j+1]-t[j] == 1:
                yield pending._replace(k=j+1, stage="break")
            pending = None


def choices(day, fraction=8, *, after=None, failures=False):
    """First observed setup for each independent hypothesis."""
    out = {}
    for event in swings(day, fraction, failures=failures):
        if day.times[event.k] < 360:
            continue
        if after is not None and event.pivots[-1] <= after:
            continue
        stage, shape = event.stage, event.shape
        out.setdefault("any_"+stage, event)
        if shape != "other":
            out.setdefault("higher_"+stage, event)
        if shape in ("step", "coil"):
            out.setdefault(stage, event)
            out.setdefault(shape+"_"+stage, event)
    return out


def region(move, unit):
    """A directional move requires half the planned stop distance."""
    return 1 if 2*move >= unit else -1 if 2*move <= -unit else 0


def location(q, event, previous):
    """Everything is relative to the breakout direction and observable before entry."""
    a, b, _, _ = event.pivots
    d = event.side
    opening = int(q.op[0])
    last = int(q.close[event.k-1])
    risk = stop_distance(last)
    before = int(q.close[a])
    trough = int(q.close[b])
    hi, lo = int(q.high[:a+1].max()), int(q.low[:a+1].min())
    upper, lower = (hi, lo) if d > 0 else (-lo, -hi)
    span = max(upper-lower, 1)
    pos = d*before-lower
    band = -1 if 3*pos < span else 1 if 3*pos > 2*span else 0
    outside = 1 if d*last > upper else -1 if d*last < lower else 0
    return dict(prior=region(d*(before-opening), risk), day=region(d*(last-opening), risk),
                band=band, outside=outside, sweep=d*trough < lower,
                three=region(d*(previous[-1][1]-previous[-3][0]), risk) if len(previous) >= 3 else None,
                yesterday=region(d*(previous[-1][1]-previous[-1][0]), risk) if previous else None,
                level=d*(event.level-opening), width=span, position=pos, risk=risk)


def gates(ctx, d):
    """The price location is frozen at the first pivot. No later high or low is used."""
    pos, width = ctx["position"], ctx["width"]
    middle, long = ctx["band"] == 0, d == 1
    return dict(long=long, middle=middle, center=long and middle,
                narrow=long and 2*width <= 5*pos <= 3*width,
                wide=long and width <= 4*pos <= 3*width,
                trend=long and ctx["three"] == 1,
                bottom=long and ctx["band"] < 0, top=long and ctx["band"] > 0,
                short_middle=not long and middle)


def baseline(day, pair, timing, prior):
    plans = timing(day, pair)
    if not plans:
        return None
    trades = plans["above_crest"]
    off = int(day.times[trades[0][0]] < 360)
    k = trades[off][0]
    event = choices(prefix(day, k)).get("break")
    if event and event.k < k and event.side == 1:
        view = prefix(day, event.k)
        if choices(view).get("break") != event or (off and trades[0][4] >= event.k):
            return None
        use = gates(location(view.q, event, prior[day.date]), 1)
        if use["center"] or use["trend"]:
            trades = replace(day, trades[0] if off else None, event.k, 1)
    return trades


def active(ranges):
    """Ten sessions at 20 ounces need $50 per day to gross the $10,000 target."""
    return len(ranges) == 20 and sum(ranges) >= 20*5000


def span(day):
    return int(day.q.high[:day.cutoff].max()-day.q.low[:day.cutoff].min())


def displacement(day, fraction, *, units=2):
    """First confirmed displacement from today's opening quote, before the main trade."""
    q, t = day.q, day.times
    j = np.arange(1, min(int(t.searchsorted(316)), day.cutoff)-1)
    anchor = int(q.op[0])
    delta = q.close[j]-anchor
    hits = np.flatnonzero((np.abs(delta)*units >= fraction*stop_distance(anchor)) &
                          (t[j+1]-t[j] == 1))
    if hits.size:
        a = int(hits[0])
        return int(j[a])+1, int(np.sign(delta[a]))
    return None


def buy_dip(day, base, threshold=5, delay=0):
    """Ten units per stop distance. The first upward crossing cancels the setup."""
    event = displacement(day, threshold, units=10)
    if not event or event[1] != -1:
        return base
    k = event[0]+delay
    if k >= base[0][0] or day.times[k]-day.times[event[0]] != delay:
        return base
    if displacement(prefix(day, event[0]), threshold, units=10) != event:
        return None
    tr = order(day, k, 1)
    if not valid(tr):
        return base
    close = min(day.cutoff, int(day.times.searchsorted(345)))
    if tr[4] >= close:
        tr = cut(tr, close)
    off = int(day.times[base[0][0]] < 360)
    if tr[4] >= base[off][0]:
        return None
    return (tr, *base[off:])
