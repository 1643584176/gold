"""Inspect the two-sided first passage after the frozen return. No trading policy."""
from collections import Counter
from statistics import mean, median

from .m1_fixed_clock import read, write
from .m1_quote_return import GROUPS, LIMITS, OUTPUT, boundary, quote
from .m1_recent import PERIOD
from .m1_recent_quotes import sessions


def passage(day, row, minutes, reference):
    """Start at the post-return open. Separate closes, next open and intrabar ranges."""
    i = row["k"]+15+row["elapsed"]
    j = i+minutes
    q = day.q
    if (minutes <= 0 or j > min(row["k"]+60, day.cutoff) or j >= len(q.op)
            or day.times[j]-day.times[i] != minutes or q.stamps[i] != row["at"]
            or quote(q, row, i, True) != row["mark"] or quote(q, row, i-1, False) != row["touch"]):
        return None
    first, intrabar, confirmed = None, None, None
    s = row["side"]
    for t in range(i, j):
        if intrabar is None:
            ask = int(q.spread[t-1]) if s < 0 else 0
            a, b = (s*(int(price)+ask-row["price"])-40 for price in (q.low[t], q.high[t]))
            up, down = max(a, b) >= 0, min(a, b) <= 2*reference
            if up or down:
                intrabar = "both" if up and down else "covered" if up else "double"
        if first is None:
            v = quote(q, row, t, False)
            sign = boundary(v, reference)
            if sign is not None:
                execution = quote(q, row, t+1, True)
                confirmed = boundary(execution, reference)
                first = dict(result=sign, wait=t-i+1, close=q.stamps[t], net=v,
                             opening=q.stamps[t+1], next_net=execution)
        if first is not None and intrabar is not None:
            break
    if first is None:
        first = dict(result="unresolved")
    end = quote(q, row, j, True)
    return dict(**first, intrabar=intrabar or "unresolved", confirmed=confirmed or "unresolved",
                change=end-row["mark"], end=end, minutes=minutes)


def summarize(paths):
    if not paths:
        return dict(n=0)
    report = dict(n=len(paths), change=mean(p["change"] for p in paths),
                  median=median(p["change"] for p in paths), end=mean(p["end"] for p in paths),
                  ended_above=sum(p["end"] >= 0 for p in paths))
    for key in ("result", "confirmed", "intrabar"):
        report[key] = Counter(p[key] for p in paths)
    return report


def comparison(paths):
    return {g: summarize([p[g] for p in paths]) for g in GROUPS}


def run():
    frozen = read(OUTPUT)
    if tuple(frozen["period"]) != PERIOD or frozen["limits"] != LIMITS:
        return None
    days = sessions()
    rows = frozen["rows"]
    available = [r for r in rows.values() if r["status"] == "returned"]
    results, detail = {}, {}
    for mode in ("original", "symmetric"):
        paired, full = [], {}
        for r in available:
            ref = r["now"] if mode == "original" else r["mark"]
            outcome = passage(days[r["day"]], r, 45-r["elapsed"], ref)
            if outcome is None:
                return None
            full[r["start"]] = outcome
        used = set()
        for p in frozen["pairs"]:
            entry = {g: rows[p[g]] for g in GROUPS}
            remaining = 45-max(r["elapsed"] for r in entry.values())
            check = dict(year=p["reclaimed"][:4], keys=p)
            for g, r in entry.items():
                if r["start"] in used or r["group"] != g:
                    return None
                used.add(r["start"])
                ref = r["now"] if mode == "original" else r["mark"]
                check[g] = passage(days[r["day"]], r, remaining, ref)
                if check[g] is None:
                    return None
            paired.append(check)
        detail[mode] = dict(paired=paired, full=full)
        results[mode] = {}
        for year in ("", "2025", "2026"):
            sample = [p for p in paired if p["year"].startswith(year)]
            pool = [r for r in available if r["day"].startswith(year)]
            general = {g: summarize([full[r["start"]] for r in pool if r["group"] == g]) for g in GROUPS}
            results[mode][year or "all"] = dict(paired=comparison(sample), full=general,
                joint=Counter("/".join(p[g]["result"] for g in GROUPS) for p in sample))
    return write("quote_return_review_recent", dict(period=PERIOD, results=results, detail=detail))


if __name__ == "__main__":
    print(run())
