"""Separate UTC view of the project's mislabeled MT5 M1 exports. Keep originals intact."""
import csv
import json
from datetime import datetime, timedelta, timezone
from functools import lru_cache
from itertools import islice

from .m1_ftmo_breaks import BUFFER, CALENDAR
from .m1_macro_events import SERVER
from .m1_market import CUTOFF_MINUTE, DATA, FILES, parse_start, session


OUTPUT = DATA/"learning"/"m1_utc"
COMMON = 19*60+45
START = "2016-10-01"
END = "2026-12-24"


def write(name, value):
    OUTPUT.mkdir(parents=True, exist_ok=True)
    path = OUTPUT/(name+".json")
    partial = path.with_suffix(".partial")
    partial.write_text(json.dumps(value, default=int, separators=(",", ":")), encoding="utf-8")
    partial.replace(path)
    return path


@lru_cache(maxsize=256)
def utc_hour(label):
    # This export uses whole-hour offsets. Reject both missing and repeated wall hours.
    local = datetime.fromisoformat(label+":00:00").replace(tzinfo=SERVER)
    if local.utcoffset() != local.replace(fold=1).utcoffset():
        return None
    return local.astimezone(timezone.utc).isoformat()[:13]


def utc_stamp(label):
    hour = utc_hour(label[:13])
    if hour and label[16:] == ":00+00:00":
        return hour+label[13:]
    return None


def build_index(files=FILES, start=START, end=END):
    """Store UTF-8 line offsets per UTC date, splitting at file and raw date boundaries."""
    days = {}
    previous = ""
    for number, path in enumerate(files):
        with path.open(encoding="utf-8", newline="") as f:
            pos = len(next(f).encode("utf-8"))
            part = None
            for line in f:
                if line[:10] >= start:
                    stamp = utc_stamp(line.split(",", 1)[0])
                    if stamp is None or stamp <= previous:
                        print("Unresolved or non-increasing minute", line[:25], previous)
                        return None
                    previous = stamp
                    date = stamp[:10]
                    if date >= end:
                        break
                    if date >= start:
                        key = date, line[:10]
                        if key != part:
                            days.setdefault(date, []).append([number, pos, 0, key[1]])
                            part = key
                        days[date][-1][2] += 1
                pos += len(line.encode("utf-8"))
    return days


def utc_day(date, index, files=FILES):
    rows = []
    for number, pos, count, original in index[date]:
        with files[number].open(encoding="utf-8", newline="") as f:
            f.seek(pos)
            for row in islice(csv.reader(f), count):
                stamp = utc_stamp(row[0])
                if not stamp or stamp[:10] != date or row[0][:10] != original:
                    return None
                row[0] = stamp
                rows.append(row)
    if len(rows) != sum(part[2] for part in index[date]):
        return None
    return session(rows)


def deadline(date):
    """First scheduled restriction, independently of the availability of quotes."""
    now = parse_start(date)
    checks = {0, 15*60+45, COMMON, CUTOFF_MINUTE}
    for known, close, end in CALENDAR.periods:
        for event in (known, close-BUFFER, close):
            if event.date() == now.date():
                checks.add(event.hour*60+event.minute)
    for minute in sorted(checks):
        if CALENDAR.phase((now+timedelta(minutes=minute)).isoformat()) != "open":
            return min(minute, CUTOFF_MINUTE)
    return CUTOFF_MINUTE


def capped(day, minute=COMMON):
    """Advance only the latest exit. Earlier project restrictions still take priority."""
    return day._replace(cutoff=min(day.cutoff, int(day.times.searchsorted(minute))))
