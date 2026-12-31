"""Reusable parsed M1 sessions for the two-year study. No orders or learned state."""
import json
from pathlib import Path
from tempfile import NamedTemporaryFile
from time import perf_counter
from zipfile import BadZipFile

import numpy as np

from . import m1_ftmo_breaks, m1_market
from .m1_fixed_clock import OUTPUT, read
from .m1_market import FILES, Day, QuoteBlock, get_day
from .m1_recent import PERIOD
from .m1_vbt_levels import signatures


def identity():
    sources = [*FILES, m1_ftmo_breaks.SCHEDULE, Path(m1_ftmo_breaks.__file__),
               Path(m1_market.__file__), Path(__file__)]
    return json.dumps([PERIOD, signatures(sources)], separators=(",", ":"))


def save_cache(path, key, days):
    stamps = "\n".join(t for day in days.values() for t in day.q.stamps).encode("utf-8")
    fields = np.concatenate([np.vstack((*d.q[1:], d.times)) for d in days.values()], axis=1)
    bounds = [(len(d.times), d.cutoff) for d in days.values()]
    with NamedTemporaryFile(dir=path.parent, delete=False) as f:
        np.savez(f, key=key, stamps=np.frombuffer(stamps, dtype=np.uint8), fields=fields,
                 bounds=np.asarray(bounds, dtype=np.int64))
    Path(f.name).replace(path)


def load_cache(path, key, dates):
    try:
        with np.load(path, allow_pickle=False) as data:
            if str(data["key"]) != key:
                return None
            stamps = data["stamps"].tobytes().decode("utf-8").splitlines()
            fields, bounds = data["fields"], data["bounds"]
    except (OSError, ValueError, KeyError, BadZipFile, EOFError):
        return None
    if fields.shape != (6, len(stamps)) or bounds.shape != (len(dates), 2):
        return None
    days, cursor = {}, 0
    for d, (length, cutoff) in zip(dates, bounds.tolist(), strict=True):
        end = cursor+length
        if (not 1 < cutoff < length or end > len(stamps)
                or stamps[cursor][:10] != d or stamps[end-1][:10] != d):
            return None
        rows = fields[:, cursor:end]
        q = QuoteBlock(stamps[cursor:end], *rows[:5])
        days[d] = Day(d, q, rows[5], cutoff, stamps[end-1])
        cursor = end
    return days if cursor == len(stamps) else None


def sessions():
    scope, index = read("base_recent_scope"), read("quote_index")
    if (not signatures(FILES) == scope["files"] == index["files"]
            or tuple(scope["period"]) != PERIOD):
        return None
    _, _, start, end = PERIOD
    dates = [d for d in sorted(index["days"]) if start <= d < end and d not in scope["closed"]]
    if dates != list(read("base_recent_plans")):
        return None
    path = OUTPUT/"recent_sessions.npz"
    key = identity()
    days = load_cache(path, key, dates) if path.exists() else None
    if days is None:
        days = {d: get_day(d, index["days"]) for d in dates}
        if any(not day or not 1 < day.cutoff < len(day.times) for day in days.values()):
            return None
        save_cache(path, key, days)
    return days


def verify():
    """Compare all integer arrays and quote labels against the original parser."""
    t = perf_counter()
    days = sessions()
    if not days:
        return None
    cold = perf_counter()-t
    t = perf_counter()
    cached = sessions()
    elapsed = perf_counter()-t
    idx = read("quote_index")["days"]
    t = perf_counter()
    for date, b in cached.items():
        a = get_day(date, idx)
        if ((a.date, a.cutoff, a.last, a.q.stamps) != (b.date, b.cutoff, b.last, b.q.stamps)
                or any(not np.array_equal(x, y) for x, y in
                       zip((*a.q[1:], a.times), (*b.q[1:], b.times), strict=True))):
            return None
    return dict(days=len(days), first=cold, cached=elapsed, raw_and_check=perf_counter()-t)


if __name__ == "__main__":
    print(verify())
