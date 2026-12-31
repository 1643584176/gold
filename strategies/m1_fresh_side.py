"""Reassess side after a regular stop. Never use the stopped candle as a new setup."""
from collections import Counter
from functools import partial
from multiprocessing import Pool

from .m1_accounts import limited
from .m1_bollinger_replay import replay
from .m1_box_reentry import tails
from .m1_clock_replay import PERIODS
from .m1_cost_turns import segments
from .m1_directional import changes
from .m1_execution import order, valid
from .m1_fixed_clock import read, write
from .m1_market import prefix
from .m1_post_stop import stopped
from .m1_retry_path import verify_slot
from .m1_reverse_signals import mirror
from .m1_setup import describe, signals


MODES = ("base", "refresh", "carry", "fresh", "repeat", "renew")


def levels(c, unit):
    """A confirmed high can be broken upward, a confirmed low downward."""
    turns = iter(changes(c, unit))
    turn = next(turns, None)
    lines = {}
    for j, price in enumerate(c):
        if turn and turn[1] == j:
            extreme, known, side = turn
            lines[-side] = (extreme, known)
            turn = next(turns, None)
        if len(lines) < 2:
            continue
        for side, (i, known) in lines.items():
            if side*(price-c[i]) > 0 >= side*(c[j-1]-c[i]):
                yield j, side, i, known


def scan(day, exit_i, unit):
    """First independent close and most recent still-valid break at this cutoff."""
    first = latest = None
    q = day.q
    for a, z in segments(day):
        a = max(a, exit_i+1)
        if a >= z:
            continue
        latest = None
        for j, side, i, known in levels(q.close[a:z].tolist(), unit):
            latest = dict(bar=j+a, side=side, pivot=i+a, confirmed=known+a,
                          line=int(q.close[i+a]), close=int(q.close[j+a]))
            if first is None:
                first = latest
        if latest and latest["side"]*(int(q.close[z-1])-latest["line"]) <= 0:
            latest = None
    return first, latest


def stamped(day, event):
    if not event:
        return None
    return {key: day.q.stamps[v] if key in ("bar", "pivot", "confirmed") else v
            for key, v in event.items()}


def next_move(day, exit_i):
    """Reuse the original rolling signal. A move underway at exit is not a new one."""
    p = signals(day)[0]
    for k in range(exit_i+2, len(p)):
        if not p[k] or p[k] == p[k-1]:
            continue
        origin, _, flags = describe(day, p, k)
        if "expires_idle" not in flags:
            return k, int(p[k]), origin
    return None


def with_second(day, head, second):
    if not valid(second):
        return head
    seq = tails(day, head[-1], second)
    if seq is None:
        return None
    return head+seq


def build(day, base, unit, raw):
    first = limited(day, base)[0]
    off = int(day.times[base[0][0]] < 360)
    head = base[:off+1]
    first_exit, side = first[4], first[1]
    paths = dict.fromkeys(MODES, base)
    if not stopped(day, first):
        return (paths, {}) if len(base) == len(head) else None
    q = day.q
    note = dict(entry=q.stamps[first[0]], exit=q.stamps[first_exit], side=side, unit=unit)
    if len(base) > len(head):
        retry = base[len(head)]
        k = retry[0]
        view = prefix(day, k)
        if (day.times[k]-day.times[k-1] != 1 or retry[1] != side or
                not verify_slot(view, first, raw[off], k, side, retry[3])):
            return None
        _, current = scan(view, first_exit, unit)
        note.update(original=q.stamps[k], current=stamped(day, current))
        if current and current["side"] != side:
            opp = mirror(day, retry)
            if mirror(day, opp)[:6] != retry[:6]:
                return None
            paths["refresh"] = with_second(day, head, opp)
            note["changed"] = valid(opp)
    # This branch must also run on days on which no original retry was scheduled.
    event, _ = scan(day, first_exit, unit)
    paths["carry"] = paths["fresh"] = head
    if event:
        k = event["bar"]+1
        note["first"] = stamped(day, event)
        if scan(prefix(day, k), first_exit, unit)[0] != event:
            return None
        if k < day.cutoff and day.times[k]-day.times[k-1] == 1:
            note["new"] = q.stamps[k]
            for m, s in (("carry", side), ("fresh", event["side"])):
                paths[m] = with_second(day, head, order(day, k, s))
        else:
            note["no_open"] = True
    paths["repeat"] = paths["renew"] = head
    move = next_move(day, first_exit)
    if move:
        k, direction, origin = move
        if next_move(prefix(day, k), first_exit) != move:
            return None
        note.update(momentum=q.stamps[k], move_side=direction, origin=origin)
        for m, s in (("repeat", side), ("renew", direction)):
            paths[m] = with_second(day, head, order(day, k, s))
    if any(seq is None or any(a[4] >= b[0] for a, b in zip(seq, seq[1:]))
           for seq in paths.values()):
        return None
    return paths, note


def plans(day, base, distance, *, units, source, events):
    result = build(day, base, units[day.date], source[day.date]["base"])
    if result is None:
        print("Signal mismatch", day.date, flush=True)
        return None
    paths, note = result
    events[day.date] = note
    counts = Counter(k for k in ("entry", "original", "current", "changed", "new", "no_open", "momentum")
                     if note.get(k))
    return paths, {m: {} for m in MODES}, dict.fromkeys(MODES, limited(day, base)), {}, counts


def run(args):
    p = args[0]
    units = {d: r["unit"] for d, r in read(f"base_{p}_scale").items()}
    events = {}
    builder = partial(plans, units=units, source=read(f"base_{p}_plans"), events=events)
    name = replay((*args, 0), study="fresh_side", modes=MODES, builder=builder)
    if name and list(events) == list(units):
        write(name+"_events", events)
        return name


if __name__ == "__main__":
    with Pool(2) as pool:
        print(pool.map(run, PERIODS))
