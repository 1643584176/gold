"""First return to a price that held after a breakout on an earlier quote day."""
from collections import deque
from dataclasses import asdict, dataclass

import numpy as np

from .m1_clock_replay import PERIODS
from .m1_cost_turns import segments, signals
from .m1_directional import changes, threshold
from .m1_execution import annotated, cut, net, order, valid
from .m1_fixed_clock import read, write
from .m1_market import FILES, get_day, parse_start, prefix
from .m1_setup import span


@dataclass(frozen=True)
class Level:
    origin: str
    pivot: str
    established: str
    side: int
    price: int
    unit: int


def known_levels(day, unit):
    """A confirmed high becomes support after a close one unit above it. Mirror lows."""
    q = day.q
    held = {}
    for a, z in segments(day):
        for p, b, turn in changes(q.close[a:z].tolist(), unit):
            side = -turn
            price = int(q.close[a+p])
            beyond = np.flatnonzero(side*(q.close[a+b+1:z]-price) >= unit)
            if not beyond.size:
                continue
            j = a+b+1+int(beyond[0])
            # This is only assessed after the complete origin session, including late quotes.
            if np.any(side*(q.close[j+1:]-price) <= 0):
                continue
            level = Level(day.date, q.stamps[a+p], q.stamps[j], side, price, unit)
            if side not in held or level.established >= held[side].established:
                held[side] = level
    return list(held.values())


def response(day, level, moves):
    """Consume a level on its first observed closing breach, even across a gap."""
    q, t = day.q, day.times
    n = min(day.cutoff, len(q.close))
    crossed = np.flatnonzero(level.side*(q.close[:n]-level.price) <= 0)
    if not crossed.size:
        return None
    j = int(crossed[0])
    info = dict(probe=j, first=q.stamps[j], opened_through=bool(
        level.side*(int(q.op[0])-level.price) <= 0))
    if j and t[j] != t[j-1]+1:
        return dict(info, status="gap")
    for b in range(j+1, n):
        if t[b] != t[b-1]+1:
            return dict(info, status="gap")
        side = moves.get(b, 0)
        if side*(int(q.close[b])-level.price) <= 0:
            continue
        return dict(info, status="reclaim" if side == level.side else "extend",
                    signal=q.stamps[b], k=b+1, direction=side)
    return dict(info, status="unresolved")


def invalidation(day, level, k, side, end):
    """Close on the next open after the first close back across the tested price."""
    after = day.q.close[k:min(end, len(day.q.close))]
    wrong = np.flatnonzero(side*(after-level.price) <= 0)
    return k+int(wrong[0])+1 if wrong.size else None


def observe(day, level, age, moves, unit):
    event = response(day, level, moves)
    if event is None:
        return {}
    record = dict(event, **asdict(level), age=age, date=day.date, scale=unit)
    if "k" not in event:
        return record
    k, side = event["k"], event["direction"]
    view = prefix(day, k)
    if (day.times[k] != day.times[k-1]+1 or k >= day.cutoff or
            response(view, level, signals(view)) != event):
        return None
    hold = order(day, k, side)
    if not valid(hold):
        return dict(record, blocked=True)
    exit_at = invalidation(day, level, k, side, hold[4])
    if exit_at is not None and invalidation(prefix(day, exit_at), level, k, side, exit_at) != exit_at:
        return None
    guard = cut(hold, exit_at) if exit_at is not None else hold
    # The direction comparison uses symmetric closing distances, never as an exit.
    path = side*(day.q.close[k:day.cutoff]-int(day.q.op[k]))
    contacts = np.flatnonzero(np.abs(path) >= unit)
    last = k+int(contacts[0]) if contacts.size else day.cutoff
    outcome = ("gap" if day.times[last]-day.times[k] != last-k else
               "none" if not contacts.size else "same" if path[last-k] > 0 else "opposite")
    return dict(record, entry=day.q.stamps[k], race=outcome, hold=net(hold), guard=net(guard),
                invalidated=exit_at is not None,
                orders=[list(x) for x in annotated(day, (hold, guard))])


def run():
    index = read("quote_index")
    if index["files"] != [[p.name, p.stat().st_size, p.stat().st_mtime_ns] for p in FILES]:
        return None
    for period, warmup, start, end in PERIODS:
        history, levels = deque(maxlen=20), deque(maxlen=5)
        frozen = read(f"base_{period}_scale")
        out, week = {}, None
        for d in sorted(index["days"]):
            if not warmup <= d < end:
                continue
            day = get_day(d, index["days"])
            current = parse_start(d).isocalendar()[:2]
            if current != week:
                week, opening = current, int(day.q.op[0])
            if len(history) == 20:
                unit = threshold(history)
                if d >= start:
                    if unit != frozen[d]["unit"] or len(levels) != 5:
                        return None
                    moves = signals(day)
                    events = []
                    for age, batch in enumerate(reversed(levels), 1):
                        for line in batch:
                            row = observe(day, line, age, moves, unit)
                            if row is None:
                                print("Prefix mismatch", d, line)
                                return None
                            if row:
                                if "k" in row:
                                    move = int(day.q.close[row["k"]-1])-opening
                                    row["week_move"] = move
                                events.append(row)
                    events.sort(key=lambda r: (r.get("k", day.cutoff), r["probe"], r["age"]))
                    out[d] = dict(weekday=parse_start(d).weekday(), week_open=opening,
                                  levels=sum(map(len, levels)), events=events)
                for batch in levels:
                    batch[:] = [line for line in batch if
                                np.all(line.side*(day.q.close-line.price) > 0)]
                levels.append(known_levels(day, unit))
            history.append(span(day))
        if list(out) != list(frozen):
            return None
        print(period, len(out), sum(len(r["events"]) for r in out.values()), flush=True)
        write(f"revisit_{period}_events", out)
    return True


if __name__ == "__main__":
    print(run())
