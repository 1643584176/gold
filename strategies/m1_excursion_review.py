"""Matched distances for path diagnosis and one-at-a-time omission of actual entries."""
import json

from .m1_accounts import defensive, reset_if_due
from .m1_bollinger_replay import CachedBook
from .m1_excursion_state import NAME, MODES, SOURCE, policy, routes, signals
from .m1_fixed_clock import read, write
from .m1_idle_swing import prepare
from .m1_lot_size import summary
from .m1_market import parse_start
from .m1_recent import PERIOD
from .m1_recent_quotes import sessions


def symmetric(day, row, starts):
    """Descriptive only. Race equal distances from the pullback close at two scales."""
    p = day.q.close
    i = row["pullback"]
    side, band = row["first_side"], row["band"]
    center = int(p[i-1])
    opposite = band["lower"]-1 if side == 1 else band["upper"]
    ahead = abs(row["extreme"]+side-center)
    behind = abs(opposite-center)
    scales = {"near": min(ahead, behind), "far": max(ahead, behind)}
    out = dict(ahead=ahead, behind=behind, extended=row["extended"])
    for j in range(i, day.cutoff-1):
        if day.times[j+1]-day.times[j] != 1 or j+1 in starts:
            break
        move = side*(int(p[j])-center)
        for key, width in scales.items():
            if key not in out and abs(move) >= width:
                out[key] = "same" if move > 0 else "opposite"
        if "far" in out:
            break
    return out


def selected_entries(log, data, m):
    return [t["entry"] for t in log if t["ounces"] == 20 and
            (m.startswith("solo_") or t["entry"] in data[t["entry"][:10]]["plans"][m]["added"])]


def omit(name, modes, rebuild, *, build_routes=routes):
    """Omit one filled signal and replay all later openings, including defensive days."""
    stored = read(name+"events")
    bases = read("base_recent_plans")
    logs = read(name+"trades")
    ledgers = read(name+"books")
    start = parse_start(PERIOD[2])
    books = {m: {x: CachedBook(start, 20) for x in (None, *selected_entries(logs[m], stored, m))}
             for m in modes[1:]}
    for d, day in sessions().items():
        base = prepare(day, bases[d])
        paths = rebuild(day, stored[d]["events"])
        if paths is None:
            return None
        normal = build_routes(day, base, paths, modes)
        if normal is None or normal[0] != stored[d]["plans"]:
            return None
        main, _, reduced, _, _ = normal[1]
        now, last = parse_start(d), parse_start(day.last)
        for m, variants in books.items():
            caches = {True: {}, False: {}}
            for stamp, book in variants.items():
                reset_if_due(book, now)
                guard = defensive(book, now) or book.finishing
                if stamp is not None and stamp[:10] == d:
                    tag = policy(m)
                    remaining = {k: v for k, v in paths[tag].items() if day.q.stamps[k] != stamp}
                    if len(remaining) != len(paths[tag])-1:
                        return None
                    changed = build_routes(day, base, {tag: remaining}, ("base", m))
                    if changed is None:
                        return None
                    seq = changed[1][2 if guard else 0][m]
                    cache = {}
                else:
                    seq = (reduced if guard else main)[m]
                    cache = caches[guard]
                if not book.step(day, now, seq, cache):
                    return None
    omissions = {}
    for m, variants in books.items():
        omissions[m] = {}
        for stamp, book in variants.items():
            book.finish(last, "pending")
            if stamp is None:
                record = [*book.record(), book.peaks, book.daily]
                if json.loads(json.dumps(record, default=int)) != ledgers[m+"-0-0"]:
                    return None
            else:
                if sum(book.daily.values()) != sum(a[3] for a in book.accounts):
                    return None
                omissions[m][stamp] = summary(book)
    return write(name+"omissions", omissions)


def run():
    source = read(SOURCE+"events")
    distances = {}

    def rebuild(day, _):
        events = source[day.date]["events"]
        result = signals(day, events)
        if result is None:
            return None
        paths, rows = result
        starts = {r["k"] for items in events.values() for r in items.values()}
        for stamp, row in rows.items():
            if "pullback" in row:
                distances[stamp] = symmetric(day, row, starts)
        return paths

    saved = omit(NAME, MODES, rebuild)
    if saved:
        write(NAME+"distances", distances)
    return saved


if __name__ == "__main__":
    print(run())
