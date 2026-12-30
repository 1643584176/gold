"""Freeze successive M1 rebounds on the close that confirms the turn. No orders."""
from collections import Counter, defaultdict, deque

from .m1_clock_replay import PERIODS
from .m1_cost_turns import segments
from .m1_directional import changes, threshold
from .m1_fixed_clock import read, write
from .m1_market import FILES, get_day, prefix
from .m1_setup import span
from .m1_staged_basis import exposed


def state(peak, now, line):
    """Signed closes. Equality is a touch, not a recovery through a level."""
    if now > line:
        return "held"
    return "lost" if peak > line else "failed"


def last_break(c, side, pivots):
    """Most recently crossed confirmed low on the descent. Preserve same-bar ties."""
    top, low = pivots[-3][0], pivots[-2][0]
    old = {c[p] for p, confirmed, turn in pivots[:-2]
           if turn == side and confirmed <= top and side*(c[p]-c[low]) > 0}
    if not old:
        return None
    for j in range(low, top, -1):
        if side*(c[j]-c[j-1]) >= 0:
            continue
        crossed = sorted(v for v in old if side*(c[j]-v) < 0 <= side*(c[j-1]-v))
        if crossed:
            return dict(bar=j, levels=crossed)
    return None


def describe(c, pivots, unit):
    """Indices are local to the continuous run. The final pivot has just been confirmed."""
    if len(pivots) < 2:
        return None
    high, now, turn = pivots[-1]
    low, up, side = pivots[-2]
    if side != -turn:
        return None
    width = side*(c[high]-c[low])
    back = side*(c[high]-c[now])
    row = dict(side=side, low=low, up=up, high=high, bar=now, unit=unit,
               bottom=c[low], peak=c[high], close=c[now], width=width,
               back=back, room=width-back, kind="single")
    if len(pivots) < 4:
        return row
    prior, prior_high = pivots[-4][0], pivots[-3][0]
    previous = side*(c[prior_high]-c[prior])
    drop = side*(c[prior]-c[low])
    lower = side*(c[prior_high]-c[high])
    # lower == drop - (width - previous). Do not count the three signs as independent.
    kind = ("larger_lower" if width > previous and lower > 0 else
            "other_lower" if lower > 0 else "not_lower")
    level = last_break(c, side, pivots)
    if level is not None:
        level["states"] = [state(side*c[high], side*c[now], side*v) for v in level["levels"]]
    row.update(prior=prior, prior_high=prior_high, old=c[prior], old_peak=c[prior_high],
               previous=previous, drop=drop, lower=lower, kind=kind, last_break=level,
               status=state(side*c[high], side*c[now], side*c[prior]) if drop > 0 else "unbroken")
    return row


def observe(day, unit, trades):
    rows, runs = [], []
    for a, z in segments(day):
        c = day.q.close[a:z].tolist()
        turns = list(changes(c, unit))
        runs.append(dict(start=a, end=z, pivots=len(turns)))
        for i in range(1, len(turns)):
            row = describe(c, turns[:i+1], unit)
            if row is None:
                return None
            end = a+row["bar"]+1
            view = prefix(day, end)
            before = view.q.close[a:].tolist()
            if row != describe(before, list(changes(before, unit)), unit):
                return None
            stamp = day.q.stamps[end-1]
            row.update(date=day.date, start=a, stamp=stamp,
                       position=exposed(trades, stamp, row["side"]))
            rows.append(row)
    return dict(runs=runs, rows=rows)


def extract(period, warmup, start, end, index):
    scale = read(f"base_{period}_scale")
    logs = defaultdict(list)
    for t in read(f"base_{period}_trades"):
        logs[t["entry"][:10]].append(t)
    history, out = deque(maxlen=20), {}
    for d in sorted(index):
        if not warmup <= d < end:
            continue
        day = get_day(d, index)
        if d >= start:
            unit = threshold(history)
            if len(history) != 20 or scale[d]["unit"] != unit:
                return None
            records = observe(day, unit, logs[d])
            if records is None:
                print("Prefix mismatch", d)
                return None
            out[d] = records
        history.append(span(day))
    if list(out) != list(scale):
        return None
    rows = [r for x in out.values() for r in x["rows"]]
    print(period, len(out), Counter(r["kind"] for r in rows),
          Counter(r["status"] for r in rows if r["kind"] == "larger_lower"), flush=True)
    return write(f"rebound_{period}_legs", out)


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
