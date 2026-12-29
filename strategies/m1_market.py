"""Project-local UTC M1 quotes, exchange closures and closed-bar views."""
import csv
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import NamedTuple

import numpy as np

from .m1_ftmo_breaks import CALENDAR


DATA = Path(__file__).resolve().parents[1]/"data"
ROOT = DATA/"learning"/"m1_current"
INDEX = DATA/"learning"/"local_replay_v1"/"quote_index.json"
FILES = tuple(DATA/"market"/f"XAUUSD_M1_{span}.csv" for span in ("2004_2016", "2016_2026"))
CUTOFF_MINUTE = 21*60+30


def parse_start(value):
    try:
        start = datetime.fromisoformat(value[:-1]+"+00:00" if value.endswith("Z") else value)
    except ValueError:
        return None
    if start.tzinfo is None:
        start = start.replace(tzinfo=timezone.utc)
    return start.astimezone(timezone.utc)


class QuoteBlock(NamedTuple):
    stamps: list
    op: np.ndarray
    high: np.ndarray
    low: np.ndarray
    close: np.ndarray
    spread: np.ndarray


def quotes(rows):
    prices = np.rint(np.asarray([r[1:5] for r in rows], dtype=float)*100).astype(np.int64)
    spreads = np.maximum(20, np.array([int(r[6]) for r in rows]))
    return QuoteBlock([r[0] for r in rows], *prices.T, spreads)


class Day(NamedTuple):
    date: str
    q: object
    times: object
    cutoff: int
    last: str


def session(rows):
    q = quotes(rows)
    times = np.array([int(t[11:13])*60+int(t[14:16]) for t in q.stamps])
    end = len(times)
    # Only the opening quote of the first liquidation bar is usable.
    for i in range(len(times)):
        if times[i] >= CUTOFF_MINUTE or CALENDAR.phase(q.stamps[i]) != "open":
            end = i
            break
    return Day(q.stamps[0][:10], q, times, end, q.stamps[-1])


def prefix(day, k):
    """The pending minute has a clock tick but no opening price or bar."""
    quotes = type(day.q)(*(v[:k] for v in day.q))
    return day._replace(q=quotes, times=np.r_[day.times[:k], day.times[k-1]+1],
                        cutoff=k+1, last=quotes.stamps[-1])


def quote_index(files=FILES, cache=INDEX):
    """Byte offsets point only at UTF-8 line boundaries. Keep the index project-local."""
    signature = [[p.name, p.stat().st_size, p.stat().st_mtime_ns] for p in files]
    if cache.exists():
        record = json.loads(cache.read_text(encoding="utf-8"))
        if record["files"] == signature:
            return record["days"]
    offsets = {}
    for n, path in enumerate(files):
        with path.open(encoding="utf-8", newline="") as f:
            pos = len(next(f).encode("utf-8"))
            prev = None
            for line in f:
                day = line[:10]
                if day != prev:
                    offsets[day] = [n, pos]
                    prev = day
                pos += len(line.encode("utf-8"))
    cache.parent.mkdir(parents=True, exist_ok=True)
    cache.write_text(json.dumps(dict(files=signature, days=offsets)), encoding="utf-8")
    return offsets


def get_day(stamp, offsets, files=FILES):
    n, pos = offsets[stamp]
    rows = []
    with files[n].open(encoding="utf-8", newline="") as f:
        f.seek(pos)
        for line in f:
            if line[:10] != stamp:
                break
            rows.append(line)
    return session(list(csv.reader(rows))) if rows else None


def save(name, data):
    ROOT.mkdir(parents=True, exist_ok=True)
    path = ROOT/(name+".json")
    temp = path.with_suffix(".partial")
    temp.write_text(json.dumps(data, default=int, separators=(",", ":")), encoding="utf-8")
    temp.replace(path)
    return path
