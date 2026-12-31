"""Describe what the regular signal could already see after a closed early position."""
from collections import Counter, defaultdict

from .m1_fixed_clock import read, write
from .m1_market import FILES, get_day, prefix


def path(view, start, side, level):
    """Count separate visits to the new side. An exact touch is not a cross."""
    end = len(view.q.close)
    if start >= end or any(view.times[i]-view.times[i-1] != 1 for i in range(start+1, end)):
        return dict(state="unknown")
    visits, returns = [], []
    above = False
    for i in range(start, end):
        delta = side*(int(view.q.close[i])-level)
        if delta > 0 and not above:
            visits.append(view.q.stamps[i])
            above = True
        elif delta < 0 and above:
            returns.append(view.q.stamps[i])
            above = False
    current = side*(int(view.q.close[-1])-level)
    state = ("unreached" if not visits else "back" if current <= 0 else
             "repeated" if returns else "first")
    return dict(state=state, visits=visits, returns=returns, delta=current)


def review():
    name = "after_morning_ten_0"
    index = read("quote_index")
    if index["files"] != [[p.name, p.stat().st_size, p.stat().st_mtime_ns] for p in FILES]:
        return None
    events = read(name+"_events")
    details, counts = {}, defaultdict(Counter)
    for date, e in events.items():
        if not e["changed"]:
            continue
        day = get_day(date, index["days"])
        stamps = day.q.stamps
        j = stamps.index(e["early"][1])
        k = stamps.index(e["base"][0][0])
        # A scheduled exit is at the open. Ignore the candle of an intrabar stop.
        first = j+int(e["reason"] == "stopped")
        info = path(prefix(day, k), first, e["base"][0][2], e["level"])
        if info["state"] != "unknown" and (
                (info["delta"] > 0) != bool(e["wait"] and e["wait"][0][0] == stamps[k])):
            return None
        details[date] = info
        g = counts[info["state"]]
        g["plans"] += 1
        g["paper"] += sum(t[3] for t in e["base"])
        g["paper_wait"] += sum(t[3] for t in e["wait"])
        g["paper_carry"] += sum(t[3] for t in e["carry"])
        if "base" in e["fills"]:
            g["traded"] += 1
            g["realized"] += sum(e["fills"]["base"])
    write(name+"_path", dict(counts=counts, details=details))
    return counts


if __name__ == "__main__":
    print(review())
