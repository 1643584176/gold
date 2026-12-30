"""Trace adjacent swing levels after a new low, mirrored for new highs. Prices in cents."""
from collections import Counter, defaultdict

import numpy as np

from .m1_fixed_clock import read, write
from .m1_market import get_day
from .m1_staged_basis import exposed


def first(x, start, predicate):
    return next((i for i in range(start, len(x)) if predicate(x[i])), None)


def retest(x, level, start, sign):
    """After the first strict exit, freeze the furthest close on the first pullback."""
    peak = start
    out = dict(result="no_pull")
    for i in range(start+1, len(x)):
        delta = sign*(x[i]-x[peak])
        if delta > 0:
            peak = i
        elif delta < 0:
            out.update(pull=i, extreme=peak, result="open")
            break
    if "pull" not in out:
        return out
    for j in range(out["pull"], len(x)):
        if x[j] == level:
            out.setdefault("touch", j)
        if sign*(x[j]-level) < 0:
            return dict(out, result="failed", decision=j)
        if sign*(x[j]-x[peak]) > 0:
            return dict(out, result="extended", decision=j)
    return out


def trace(x, width):
    """Offsets start at the first close below L2. Zero is L2 and width is L1."""
    out = dict(depth=-x[0], recovery="absent")
    r = first(x, 1, lambda p: p > 0)
    limit = len(x) if r is None else r
    out["deepest"] = -min(x[:limit])
    out["low_touch"] = next((i for i in range(1, limit) if x[i] == 0), None)
    if r is None:
        if out["low_touch"] is not None:
            out["recovery"] = "touch_only"
        return out
    out.update(back=r, recovery="direct" if x[r] > width else
               "at_upper" if x[r] == width else "inside")
    a = first(x, r, lambda p: p > width or p < 0)
    stop = len(x) if a is None else a
    out["upper_touch"] = next((i for i in range(r, stop) if x[i] == width), None)
    out["lower_touch"] = next((i for i in range(r, stop) if x[i] == 0), None)
    if a is None:
        return dict(out, race="unfinished")
    direction = 1 if x[a] > width else -1
    out.update(exit=a, race="upper" if direction == 1 else "lower")
    out["test"] = retest(x, width if direction == 1 else 0, a, direction)
    if direction == -1:
        later = first(x, a+1, lambda p: p > width)
        if later is not None:
            out["later"] = later
            out["later_test"] = retest(x, width, later, 1)
    return out


def phases(path):
    result = {"break": 0}
    for k in ("back", "upper_touch", "lower_touch", "exit", "later"):
        if path.get(k) is not None:
            result[k] = path[k]
    for prefix in ("", "later_"):
        test = path.get(prefix+"test", {})
        for k in ("pull", "decision"):
            if k in test:
                result[prefix+k] = test[k]
    return result


def breakpoints(day, rows, reference):
    """Resolve both boundaries from C and keep the newest setup at a shared break."""
    q = day.q
    selected, discarded = {}, []
    for row in rows:
        if row["kind"] != "larger_lower" or row["room"] <= 0:
            continue
        i = row["start"]+row["bar"]
        if q.stamps[i] != row["stamp"] or q.close[i] != row["close"]:
            return None
        end = day.cutoff
        gaps = np.flatnonzero(np.diff(day.times[i:end]) != 1)
        if gaps.size:
            end = i+1+int(gaps[0])
        y = row["side"]*(q.close[i+1:end]-row["bottom"])
        hits = np.flatnonzero((y < 0) | (y > row["width"]))
        old = reference[row["stamp"]]["edge"]
        if not hits.size:
            if old["result"] != ("gap" if gaps.size else "cutoff"):
                return None
            continue
        j = int(hits[0])
        b = i+1+j
        if old["stamp"] != q.stamps[b] or old["result"] != ("low" if y[j] < 0 else "high"):
            return None
        if y[j] >= 0:
            continue
        if b in selected:
            discarded.append(selected[b][0]["stamp"])
        selected[b] = row, end
    return selected, discarded


def observe(day, b, end, row, trades):
    q, s, width = day.q, row["side"], row["drop"]
    x = (s*(q.close[b:end]-row["bottom"])).tolist()
    if not x or x[0] >= 0 or width <= 0:
        return None
    path = trace(x, width)
    cut = "gap" if end < day.cutoff else "cutoff"
    record = dict(source=row["stamp"], day=day.date, side=s, width=width, unit=row["unit"],
                  old=row["old"], bottom=row["bottom"], path=path, limit=cut,
                  last=q.stamps[end-1], phases={})
    for key, t in phases(path).items():
        # The recorded event must already be visible without any subsequent close.
        known = trace(x[:t+1], width)
        if phases(known).get(key) != t:
            return None
        if key == "decision" and known["test"] != path["test"]:
            return None
        i = b+t
        mid = int(q.close[i-19:i+1].sum()) if i >= 19 else None
        record["phases"][key] = dict(stamp=q.stamps[i], price=int(q.close[i]), offset=x[t],
            remaining=width-x[t], position=exposed(trades, q.stamps[i], s), mean20=mid)
    # Bollinger comparison starts at the new low, never at a later selected bottom.
    middle = next((j for j in range(max(b, 19), end)
                   if s*(20*int(q.close[j])-int(q.close[j-19:j+1].sum())) >= 0), None)
    if middle is not None:
        record["middle"] = dict(stamp=q.stamps[middle], price=int(q.close[middle]),
                                offset=middle-b, mean20=int(q.close[middle-19:middle+1].sum()))
    return record


def outcomes(day, b, end, rec):
    """Each race starts afresh at the observed close. The hit bar cannot score itself."""
    q, result = day.q, {}
    for key, t in phases(rec["path"]).items():
        i = b+t
        delta = rec["side"]*(q.close[i+1:end]-q.close[i])
        hits = np.flatnonzero(np.abs(delta) >= rec["unit"])
        if hits.size:
            j = int(hits[0])
            result[key] = dict(result="up" if delta[j] > 0 else "down",
                               stamp=q.stamps[i+1+j], price=int(q.close[i+1+j]))
        else:
            result[key] = dict(result=rec["limit"], stamp=rec["last"], price=int(q.close[end-1]))
    return result


def extract(period, index):
    legs = read(f"rebound_{period}_legs")
    reference = read(f"rebound_{period}_paths")["outcomes"]
    logs = defaultdict(list)
    for t in read(f"base_{period}_trades"):
        logs[t["entry"][:10]].append(t)
    data, future, duplicates = {}, {}, []
    for d, src in legs.items():
        events = data[d] = []
        if not any(r["kind"] == "larger_lower" and r["room"] > 0 for r in src["rows"]):
            continue
        day = get_day(d, index)
        result = breakpoints(day, src["rows"], reference)
        if result is None:
            return None
        selected, skipped = result
        duplicates.extend(skipped)
        for b, (row, end) in sorted(selected.items()):
            rec = observe(day, b, end, row, logs[d])
            if rec is None:
                return None
            events.append(rec)
            future[rec["source"]] = outcomes(day, b, end, rec)
    print(period, len(future), len(duplicates),
          Counter(r["path"]["recovery"] for events in data.values() for r in events), flush=True)
    write(f"levels_{period}_paths", data)
    write(f"levels_{period}_outcomes", dict(future=future, duplicates=duplicates))
    return data
