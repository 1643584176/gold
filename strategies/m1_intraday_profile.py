"""Classify each expansion by the day's most frequent prior closing price range."""
from collections import Counter, deque

import numpy as np

from .m1_accounts import limited
from .m1_fixed_clock import read, write
from .m1_intraday_vacancy import priority
from .m1_intraday_wave import SOURCE, Study, band, evaluate, history_row, scan
from .m1_market import get_day, prefix
from .m1_recent import PERIOD
from .m1_two_directions import step


LABEL = "intraday_profile"
KINDS = ("launch", "fringe", "extended", "retest")
MODES = ("base", "all_day", *KINDS, *("edge_"+m for m in KINDS))


def location(day, j, edge=False):
    """At close j, bin only earlier closes. Keep all co-leaders, never resolve ties by profit."""
    q = day.q
    width = step(day, j)
    anchor = int(q.op[0])-(0 if edge else width//2)
    codes = (q.close[:j]-anchor)//width
    bins, totals = np.unique(codes, return_counts=True)
    top = int(totals.max())
    leaders = bins[totals == top]
    result = dict(width=width, count=top, lows=[anchor+int(i)*width for i in leaders])
    if len(leaders) != 1:
        return dict(result, kind="tie")
    if top < 2:
        return dict(result, kind="sparse")
    last = int(np.flatnonzero(codes == leaders[0])[-1])
    lo = result["lows"][0]
    hi = lo+width
    if day.times[j]-day.times[last] != j-last:
        kind = "gap"
    elif q.close[j] < hi:
        kind = "inside_or_below"
    elif q.close[j-1] < lo:
        kind = "jump"
    elif q.close[j-1] < hi:
        kind = "launch"
    elif q.close[j-1] < hi+width:
        kind = "fringe"
    else:
        kind = "extended"
    return dict(result, kind=kind, last=last)


def inspect(day, events, edge=False):
    """Keep a frozen upper edge for a single pullback until another wave or quote gap."""
    q = day.q
    n = min(len(q.close), day.cutoff-1)
    rows, active = {}, None
    signals = {k-1: side for k, label, side in events if label == "expand" and k <= n}
    for j in range(1, n):
        if day.times[j]-day.times[j-1] != 1 or day.times[j+1]-day.times[j] != 1:
            active = None
            continue
        if j in signals:
            active = None
            if signals[j] == 1:
                row = location(day, j, edge)
                rows[j+1] = row
                if row["kind"] in KINDS[:3]:
                    active = row
        elif active is not None:
            lo = active["lows"][0]
            hi = lo+active["width"]
            if q.low[j] <= hi:
                if q.low[j] >= lo and q.close[j] >= hi:
                    active["retest"] = j+1
                active = None
    return rows


def choices(rows):
    return {m: [v["retest"] for v in rows.values() if "retest" in v] if m == "retest"
            else [k for k, v in rows.items() if v["kind"] == m] for m in KINDS}


def context(day, events):
    entries = [k for k, label, side in events if label == "expand" and side == 1]
    selected = dict(all_day=entries)
    records = {}
    for tag in ("", "edge_"):
        rows = inspect(day, events, bool(tag))
        if list(rows) != entries:
            return None
        for k, row in rows.items():
            # The breakout cannot depend on a later retest or the opening quote at k.
            if location(prefix(day, k), k-1, bool(tag)) != {a: b for a, b in row.items() if a != "retest"}:
                return None
            if "retest" in row:
                snap = inspect(prefix(day, row["retest"]), events, bool(tag))
                if snap.get(k) != row:
                    return None
        selected.update({tag+m: v for m, v in choices(rows).items()})
        records[tag or "center"] = {day.q.stamps[k]: dict(v, **(
            {"retest": day.q.stamps[v["retest"]]} if "retest" in v else {})) for k, v in rows.items()}
    return selected, records


class Profile(Study):
    def __init__(self, signals, modes=MODES, select=context):
        super().__init__(signals, modes=modes)
        self.select = select
        self.days = {}
        index = read("quote_index")["days"]
        warmup = read("base_recent_scope")["warmup"]
        self.history = deque((history_row(get_day(d, index)) for d in warmup), maxlen=20)
        self.last = warmup[-1]

    def schedule(self, day, base, mode, times, info):
        return priority(day, base, times, True)

    def __call__(self, day, base, distance):
        source = self.signals[day.date]
        if source["previous"] != self.last or self.last >= day.date:
            return None
        curve = band(self.history)
        events = scan(day, curve)
        if [list(e) for e in events] != source["events"]:
            return None
        for k, label, side in events:
            if label == "expand" and scan(prefix(day, k), curve)[-1:] != [(k, label, side)]:
                return None
        self.last = day.date
        self.history.append(history_row(day))
        result = self.select(day, events)
        if result is None:
            return None
        entries, info = result
        paths, data = dict(base=base), {}
        guard = limited(day, base)
        for m in self.modes[1:]:
            times = entries[m]
            if (times != sorted(set(times)) or
                    any(k <= 0 or k >= day.cutoff or day.times[k]-day.times[k-1] != 1 for k in times)):
                return None
            plan = self.schedule(day, base, m, times, info)
            if plan is None:
                return None
            seq, data[m] = plan
            data[m]["eligible"] = [day.q.stamps[k] for k in times]
            if any(t[4] >= u[0] for t, u in zip(seq, seq[1:])):
                return None
            paths[m] = seq
            for t in (*seq, *guard):
                self.expected[m][day.q.stamps[t[0]]] = [t[1], t[2], t[3], day.q.stamps[t[4]]]
        self.days[day.date] = dict(events=info, plans=data)
        return paths, dict.fromkeys(self.modes, {}), dict.fromkeys(self.modes, guard), {}, Counter()


def audit(name, study):
    """Reject drift in either reference and retain paired results across all starts and costs."""
    old = "intraday_vacancy_recent_0_"
    books, logs, wins, stats = (read(name+"_"+s) for s in ("books", "trades", "windows", "summary"))
    previous = read(old+"books")
    if (logs["all_day"] != read(old+"trades")["all_day"] or
            wins["all_day"] != read(old+"windows")["all_day"] or
            any(v != previous[k] for k, v in books.items() if k.startswith("all_day-"))):
        return None
    audit_rows = {}
    for m in study.modes[1:]:
        raw = [r["plans"][m] for r in study.days.values()]
        extra = {s for r in raw for s in r["added"]}
        actual = [t for t in logs[m] if t["entry"] in extra and t["ounces"] == 20]
        if (not actual or any(t["exit"] >= u["entry"] for t, u in zip(logs[m], logs[m][1:]))
                or sum(t["pnl"] for t in logs[m]) != stats[m+"-0-0"]["net"]):
            return None
        checks = dict(eligible=sum(len(r["eligible"]) for r in raw),
                      eligible_days=sum(bool(r["eligible"]) for r in raw),
                      planned=len(extra), actual=len(actual))
        for ref in ("base", "all_day"):
            if [a[0] for a in wins[m]] != [b[0] for b in wins[ref]]:
                return None
            changes = [[b[0], b[2], b[3], a[2], a[3]] for a, b in zip(wins[m], wins[ref])
                       if a[2] != b[2]]
            paired = {}
            for cost in (0, 20, 40):
                rows = []
                for i in range(14):
                    key, ctl = f"{m}-{i}-{cost}", f"{ref}-{i}-{cost}"
                    daily, baseline = books[key][-1], books[ctl][-1]
                    if daily.keys() != baseline.keys():
                        return None
                    diff = [v-baseline[d] for d, v in daily.items()]
                    if sum(diff) != stats[key]["net"]-stats[ctl]["net"]:
                        return None
                    rows.append([sum(diff), sum(sorted(diff)[:-5]),
                                 stats[key]["passed"]-stats[ctl]["passed"]])
                paired[cost] = rows
            checks[ref] = dict(changes=changes, paired=paired)
        audit_rows[m] = checks
    write(name+"_events", study.days)
    return write(name+"_audit", audit_rows)


def run(label=LABEL, modes=MODES, select=context, *, planner=Profile):
    data = read(SOURCE)
    if tuple(data["period"]) != PERIOD:
        return None
    study = planner(data["signals"], modes, select)
    if evaluate(label, study):
        return audit(label+"_recent_0", study)
    return None


if __name__ == "__main__":
    print(run())
