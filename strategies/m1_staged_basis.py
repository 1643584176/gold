"""Two adjacent breakout days as a hypothetical inventory. No orders or overnight account."""
from collections import Counter, defaultdict, deque
from dataclasses import asdict

import numpy as np

from .m1_clock_replay import PERIODS
from .m1_directional import threshold
from .m1_fixed_clock import read, write
from .m1_level_revisit import known_levels
from .m1_market import FILES, get_day, prefix
from .m1_setup import span


def value(price, spread, side):
    """Signed liquidation value per ounce in cents, including exit slippage and fee."""
    return side*price-20-(spread if side < 0 else 0)


def lot(day, line):
    """Use an observed, executable next open. The last intact line is known only at day end."""
    q = day.q
    j = q.stamps.index(line.established)
    k, s = j+1, line.side
    if k >= day.cutoff or day.times[k]-day.times[j] != 1:
        return None
    bid, spread = int(q.op[k]), int(q.spread[j])
    return dict(**asdict(line), stamp=q.stamps[k], k=k, bid=bid, spread=spread,
                paid=s*bid+20+(spread if s > 0 else 0))


def make_basis(prev, day, one, two):
    """Signed prices increase with favorable moves. Keep half cents as integer double cents."""
    q, s = day.q, one["side"]
    if np.any(s*(q.close-one["price"]) <= 0):
        return "old_level_touched"
    if value(two["bid"], two["spread"], s) <= one["paid"]:
        return "first_not_profitable"
    high = int(max(prev.q.high.max(), q.high.max()))
    low = int(min(prev.q.low.min(), q.low.min()))
    mid = one["paid"]+two["paid"]
    refs = dict(first=2*one["paid"], second=2*two["paid"], combined=mid,
                old_first=s*2*one["price"], old_second=s*2*two["price"],
                range_mid=s*(high+low), open_mid=s*(one["bid"]+two["bid"]))
    mark = 2*value(q.close[two["k"]:], q.spread[two["k"]:], s)
    history = "under" if mark[-1] <= mid else "revisited" if mark.min() <= mid else "intact"
    start = 2*value(two["bid"], two["spread"], s)
    return dict(one=one, two=two, side=s, refs=refs, day2=history, start2=int(start-mid),
                last2=int(mark[-1]-mid), high=high, low=low, contacts={})


def exposed(trades, stamp, side):
    """Inventory after this minute closes. Exits during it have already taken place."""
    t = next((t for t in trades if t["entry"] <= stamp < t["exit"]), None)
    if t is None:
        return "flat"
    return "aligned" if t["side"] == side else "opposed"


def contact(day, i, row, name, trades, age):
    q, t, s = day.q, day.times, row["side"]
    level = row["refs"][name]
    cash = name in ("combined", "first", "second")
    x = 2*value(q.close[i], q.spread[i], s) if cash else 2*s*q.close[i]
    # A first-bar close does not reveal when the move across the line began.
    if i >= day.cutoff:
        mode = "late"
    elif i == 0:
        mode = "opening"
    elif t[i]-t[i-1] != 1:
        mode = "gap"
    else:
        mode = "continuous"
    return dict(date=day.date, age=age, bar=i, stamp=q.stamps[i], mode=mode,
                position=exposed(trades, q.stamps[i], s), bid=int(q.close[i]),
                spread=int(q.spread[i]), margin2=int(x-level))


def follow(day, row, trades, age):
    """Record each reference independently, including touches after the project cutoff."""
    q, s = day.q, row["side"]
    raw, marks = 2*s*q.close, 2*value(q.close, q.spread, s)
    for name, price in row["refs"].items():
        if name in row["contacts"]:
            continue
        cash = name in ("combined", "first", "second")
        series = marks if cash else raw
        if series.min() > price:
            continue
        i = int(np.argmax(series <= price))
        touch = contact(day, i, row, name, trades, age)
        view = prefix(day, i+1)
        frozen = 2*value(view.q.close, view.q.spread, s) if cash else 2*s*view.q.close
        if (frozen[-1] > price or np.any(frozen[:-1] <= price)
                or touch != contact(view._replace(cutoff=day.cutoff), i, row, name, trades, age)):
            return False
        row["contacts"][name] = touch
    return True


def extract(period, warmup, start, end, index):
    scale = read(f"base_{period}_scale")
    logs = defaultdict(list)
    for t in read(f"base_{period}_trades"):
        logs[t["entry"][:10]].append(t)
    history, previous, old = deque(maxlen=20), None, {}
    open_rows, rows, counts = [], [], Counter()
    for d in sorted(index):
        if not warmup <= d < end:
            continue
        day = get_day(d, index)
        current = {}
        if len(history) == 20:
            unit = threshold(history)
            if d >= start and scale[d]["unit"] != unit:
                return None
            current = {line.side: lot(day, line) for line in known_levels(day, unit)}
        if d >= start:
            survivors = []
            for age, row in open_rows:
                if not follow(day, row, logs[d], age):
                    return None
                if len(row["contacts"]) < len(row["refs"]):
                    survivors.append((age+1, row))
            open_rows = survivors
            for s in sorted(old.keys() & current.keys()):
                counts["adjacent"] += 1
                if not old[s] or not current[s]:
                    counts["no_open"] += 1
                    continue
                row = make_basis(previous, day, old[s], current[s])
                if isinstance(row, str):
                    counts[row] += 1
                    continue
                counts["formed"] += 1
                rows.append(row)
                open_rows.append((1, row))
        history.append(span(day))
        previous, old = day, current
    print(period, counts, Counter(r["day2"] for r in rows),
          Counter(r["contacts"].get("combined", {}).get("mode", "censored") for r in rows), flush=True)
    return write(f"staged_{period}_basis", dict(counts=counts, rows=rows))


def run():
    idx = read("quote_index")
    if idx["files"] != [[p.name, p.stat().st_size, p.stat().st_mtime_ns] for p in FILES]:
        return None
    for args in PERIODS:
        if not extract(*args, idx["days"]):
            return None
    return True


if __name__ == "__main__":
    print(run())
