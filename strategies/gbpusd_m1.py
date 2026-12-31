"""GBPUSD M1. One price unit is 0.00001, one money unit is a US cent."""
import csv
from dataclasses import dataclass
from datetime import date
from itertools import chain, groupby

import numpy as np

from .m1_accounts import local
from .m1_market import DATA, QuoteBlock


SOURCE = DATA / "market/GBPUSD_M1_2016_2026.csv"
OUTPUT = DATA / "learning/gbpusd"
LOTS = 2
VALUE = LOTS * 100  # cents per fifth decimal
COMMISSION = LOTS * 500
SLIP = 1
STEP = 250
CUTOFF = 19 * 60
MODES = ("shift_follow", "round_follow", "shift_fade", "round_fade")


def sessions(start, end):
    with SOURCE.open(encoding="utf-8", newline="") as stream:
        rows = csv.reader(stream)
        next(rows)
        for day, group in groupby(rows, key=lambda r: r[0][:10]):
            if day < start:
                continue
            if day >= end:
                break
            data = list(group)
            stamps = [r[0] for r in data]
            minutes = np.array([int(t[11:13])*60 + int(t[14:16]) for t in stamps])
            prices = np.rint(np.asarray([r[1:5] for r in data], dtype=float)*100000).astype(int)
            spreads = np.maximum(5, [int(r[6]) for r in data])
            yield day, minutes, QuoteBlock(stamps, *prices.T, spreads)


def crossings(minutes, closes):
    """A fresh passage between adjacent quarter figures, ignoring repeated touches."""
    anchor = None
    previous = None
    for i, (minute, price) in enumerate(zip(minutes, closes)):
        if minute >= CUTOFF-1:
            break
        if i == 0 or minute != minutes[i-1]+1:
            anchor = price if price % STEP == 0 else None
        elif price != previous:
            up = price > previous
            level = (price // STEP if up else -(-price // STEP)) * STEP
            if (previous < level <= price or price <= level < previous) and level != anchor:
                if anchor is not None and abs(level-anchor) == STEP and minute >= 59:
                    yield i, level, 1 if up else -1
                anchor = level
        previous = price


@dataclass(frozen=True)
class Fill:
    entry: str
    exit: str
    side: int
    price: int
    fill: int
    reason: str
    pnl: int
    high: int
    low: int
    dd: int
    gaps: tuple


def execute(q, minutes, k, side, cutoff):
    """Entry and forced exits use opens. Only the stop can fill intrabar."""
    ask = q.spread[k-1:cutoff]
    entry = int(q.op[k]) + (int(ask[0]) if side > 0 else 0) + side*SLIP
    stop = entry - side*STEP
    active = slice(k, cutoff)
    spread = ask[:cutoff-k] if side < 0 else 0
    worst = (q.low[active] if side > 0 else q.high[active]) + spread
    best = (q.high[active] if side > 0 else q.low[active]) + spread
    closes = q.close[active] + (q.spread[active] if side < 0 else 0)
    hits = np.flatnonzero(side*(worst-stop) <= 0)
    wins = np.flatnonzero(side*(closes-entry) >= 2*STEP)
    reason, j = "cutoff", cutoff
    if len(wins):
        reason, j = "profit", k + int(wins[0]) + 1
    if len(hits) and k + int(hits[0]) < j:
        reason, j = "stop", k + int(hits[0])
    if j == len(minutes):
        return None
    opening = int(q.op[j]) + (int(ask[j-k]) if side < 0 else 0)
    inside = reason == "stop" and side*(opening-stop) > 0
    fill = (stop if inside else opening) - side*SLIP
    pnl = side*(fill-entry)*VALUE - COMMISSION
    # Reserve both commissions, mark the favorable extreme first for conservative DD.
    top = side*(best[:j-k]-entry)*VALUE - COMMISSION
    low = side*(worst[:j-k]-entry)*VALUE - COMMISSION
    last = int(best[j-k]) if inside else opening
    high_path = np.r_[top, max(pnl, side*(last-entry)*VALUE-COMMISSION)]
    low_path = np.r_[low, pnl]
    gaps = tuple((q.stamps[i], q.stamps[i+1])
                 for i in k+np.flatnonzero(np.diff(minutes[k:j+1]) > 1))
    dd = int((np.maximum.accumulate(high_path)-low_path).max())
    return j, Fill(q.stamps[k], q.stamps[j], side, entry, fill, reason, pnl,
                   int(high_path.max()), int(low_path.min()), dd, gaps)


def level_signals(events):
    for i, level, direction in events:
        kind = "shift" if level % (2*STEP) else "round"
        yield i, {kind+"_follow": direction, kind+"_fade": -direction}


def plans(q, minutes, signals, modes=MODES, limit=2):
    cutoff = int(minutes.searchsorted(CUTOFF))
    orders = {mode: [] for mode in modes}
    busy = dict.fromkeys(modes, -1)
    for i, choices in signals:
        k = i+1
        if k >= cutoff or minutes[k] != minutes[i]+1:
            continue
        for mode, side in choices.items():
            if len(orders[mode]) >= limit or i <= busy[mode]:
                continue
            result = execute(q, minutes, k, side, cutoff)
            if result is None:
                print("Missing liquidation quote", mode, q.stamps[k])
                return None
            busy[mode], trade = result
            if local(trade.exit) != trade.exit[:10] or local(trade.entry) != trade.entry[:10]:
                return None
            orders[mode].append(trade)
    return orders


def prepare(start, end, other=None):
    days = {}
    stream = sessions(start, end)
    current = next(stream, None)
    for following in chain(stream, [None]):
        if current is None:
            return None
        day, minutes, q = current
        current = following
        # If a session stops updating before liquidation, use only the next open.
        if minutes[-1] < CUTOFF and following:
            next_day, next_minutes, next_q = following
            q = QuoteBlock(q.stamps + next_q.stamps[:1],
                           *(np.r_[v, w[:1]] for v, w in zip(q[1:], next_q[1:])))
            elapsed = (date.fromisoformat(next_day)-date.fromisoformat(day)).days
            minutes = np.r_[minutes, 1440*elapsed+next_minutes[0]]
        times = minutes.tolist()
        closes = q.close.tolist()
        if np.any(np.diff(minutes) <= 0):
            return None
        if other is None:
            events = list(crossings(times, closes))
            for event in events:
                n = event[0]+1
                if list(crossings(times[:n], closes[:n]))[-1:] != [event]:
                    return None
            orders = plans(q, minutes, level_signals(events))
        else:
            orders = other(day, minutes, q)
        if orders is None:
            return None
        days[day] = orders
    return days
