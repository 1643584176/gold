"""Shared account audits and duration diagnostics for full and equal-length samples."""
from collections import Counter
from statistics import median

from . import m1_equal_count as equal
from . import m1_outside_count as full
from . import m1_outside_profile_review as checks
from .m1_fixed_clock import read, write
from .m1_recent_quotes import sessions
from .m1_shift_timing import checked


def durations(rows):
    """Show how often the outside segment was too short to set a new maximum."""
    return dict(events=len(rows), old_two=sum(r["before"] == 2 for r in rows),
                two_minutes=sum(r["history"] == 2 for r in rows),
                longer_outside=sum(r["duration"] > r["history"] for r in rows),
                cannot_reach=sum(r["duration"] < r["before"] for r in rows),
                cannot_exceed=sum(r["duration"] <= r["before"] for r in rows),
                medians={k: median(r[k] for r in rows) for k in ("history", "duration", "before")}
                if rows else {})


def crossing(day, row, order):
    """Coverage on the original path only. Never replace an exit or credit a mark."""
    q, side = day.q, order["side"]
    end = q.stamps.index(order["exit"])
    lo, hi = row["new"]["lower"], row["new"]["upper"]
    reached = back = lost = None
    for j in range(row["k"], end-1):
        if day.times[j+1]-day.times[j] != 1:
            break
        close = int(q.close[j])+(int(q.spread[j]) if side < 0 else 0)
        beyond = close >= hi if side > 0 else close < lo
        if reached is None:
            if beyond and side*(close-order["price"]) > 30:
                reached = q.stamps[j]
        elif not beyond:
            if back is None:
                back = q.stamps[j]
            if (close < lo if side > 0 else close >= hi):
                lost = q.stamps[j]
                break
    return dict(reached=reached, back=back, lost=lost, settled=order["pnl"])


def diagnostics(study):
    data, trades, audit, marks, omitted, restored, paths = (
        read(study.NAME+x) for x in ("events", "trades", "audit", "marks", "omissions", "restored", "paths"))
    rows = {k: r for day in data.values() for k, r in day["events"].items()}
    if any(set(omitted[m]) != set(checked(trades[m], data, m)) for m in study.MODES[1:]):
        return None
    if any(set(group) != set(audit[m]["direct"]) for m, group in restored.items()):
        return None
    previous = read(full.profile.NAME+"marks")
    for m, group in marks.items():
        if any({**previous[m][k], "state": rows[k]["state"]} != t for k, t in group.items()):
            return None
    counts = Counter(r["state"] for r in rows.values())
    samples = {label: durations([r for r in rows.values() if r["state"] == label])
               for label in (*study.GROUPS, "equal")}
    two = {k: r for k, r in rows.items() if r.get("before") == 2 and r["state"] in study.GROUPS}
    other = {k: r for k, r in rows.items() if r.get("before", 0) > 2 and r["state"] in study.GROUPS}
    comparisons = {}
    for label, series in (("old_two", two), ("old_larger", other)):
        comparisons[label] = dict(groups=Counter(r["state"] for r in series.values()),
                                  matched=checks.matched(series, paths["races"], labels=study.GROUPS))
    exposure = {}
    for m, group in marks.items():
        exposure[m] = {}
        for label in study.GROUPS:
            tickets = {k: t for k, t in group.items() if t["state"] == label}
            hit = [t for t in tickets.values() if t["first"] is not None]
            exposure[m][label] = dict(actual=len(tickets), hit=len(hit),
                                      later_loss=sum(t["pnl"] < 0 for t in hit),
                                      old_two=sum(rows[k]["before"] == 2 for k in tickets))
    changes = {g: Counter(r["state"] for r in rows.values() if r.get("unbalanced") == g)
               for g in (*study.GROUPS, "equal")} if study is equal else {}
    if study is full:
        days = sessions()
        coverage = {m: {k: crossing(days[k[:10]], rows[k], trade)
                        for k, trade in checked(trades[m], data, m).items()
                        if rows[k].get("geometry") in full.profile.GROUPS}
                    for m in full.CONTROLS[1:]}
        write(full.NAME+"crossings", coverage)
    return write(study.NAME+"diagnostics", dict(counts=counts, durations=samples, exposure=exposure,
                                                comparisons=comparisons, transitions=changes))


def run():
    for study in (full, equal):
        for check in (checks.validate, checks.audit, checks.omissions, checks.restore_one,
                      checks.raw_review, diagnostics):
            if not check(study):
                return None
    return full.NAME, equal.NAME


if __name__ == "__main__":
    print(run())
