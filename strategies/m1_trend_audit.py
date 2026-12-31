"""Retrospective attribution on known cohorts. No historical labels feed the strategy."""
from collections import Counter

from .m1_accounts import limited
from .m1_bollinger_replay import replay
from .m1_fixed_clock import read, write
from .m1_idle_swing import prepare
from .m1_live_structure import opposite, stream
from .m1_market import get_day, prefix
from .m1_pivot_capacity import GOAL
from .m1_recent import PERIOD
from .m1_recent_quotes import sessions
from .m1_two_directions import Major, direction, step


SOURCE = "trend_record_recent_0_"
MODES = ("base", "advanced_skip", "except", "only")


def attribution():
    events = read(SOURCE+"events")["plans"]
    target = read(SOURCE+"books")
    changes = {d for d, r in events.items() if r["eligible"] and r["group"] == "advanced"}
    a, b = (target[k+"-0-0"][0] for k in MODES[:2])
    match = next(((x, y) for x, y in zip(a, b) if x[0] == y[0] and x[1] != y[1]
                  and x[2] == y[2] == "target_reached"), None)
    if not match:
        return None
    dates = [d for d in changes if match[0][0][:10] <= d <= min(x[1][:10] for x in match)]
    if len(dates) != 1:
        return None
    focus = dates[0]

    def rebuild(day, base, distance):
        paths = dict.fromkeys(MODES, base)
        if day.date in changes:
            pos = int(day.times[base[0][0]] < 360)
            paths["advanced_skip"] = paths["only" if day.date == focus else "except"] = base[:pos+1]
        return paths, dict.fromkeys(MODES, {}), dict.fromkeys(MODES, limited(day, base)), {}, Counter()

    name = replay((*PERIOD, 0), study="trend_audit", modes=MODES, builder=rebuild)
    if not name:
        return None
    books = read(name+"_books")
    if any(books[key] != value for key, value in target.items() if key.startswith("advanced_skip-")):
        return None
    dates = {m: [a[1][:10] for a in books[m+"-0-0"][0] if a[2] == "target_reached"] for m in MODES}
    print(focus, dates)
    return dict(focus=focus, dates=dates)


def recovery(day, tr, j, end, launch, level):
    """Follow a profitable trade from a new adverse break. Marks include exit costs."""
    k, side = tr[:2]
    q = day.q
    best = int(q.close[k:j+1].max() if side > 0 else q.close[k:j+1].min())
    row = dict(best=best, outcome="exit")
    for i in range(j+1, end):
        if day.times[i]-day.times[i-1] != 1:
            row["outcome"] = "gap"
            break
        price = int(q.close[i])
        mark = int(tr[7][i-k])
        if mark <= 0:
            row.update(outcome="flat", at=q.stamps[i], remaining=mark)
            break
        if "recovered" not in row:
            if side*(price-launch) < 0:
                continue
            row["recovered"] = q.stamps[i]
        if side*(price-best) > 0:
            row.update(outcome="new", at=q.stamps[i], remaining=mark)
            break
        if side*(price-launch) < 0 and "lost" not in row:
            row.update(lost=q.stamps[i], retained=mark)
        if side*(price-level) < 0:
            row.update(outcome="failed", at=q.stamps[i], remaining=mark)
            break
    return row


def uncovered():
    """Classify missed regular fills without using them to decide orders."""
    capacity = read("pivot_capacity_recent")
    accounts = read("recent_sequence")["accounts"]
    observed = read("pivot_race_recent_0_events")["observed"]
    known = {r["entry"] for r in observed if r["selected"]}
    wanted = set()
    for frozen, a in zip(accounts, capacity["accounts"], strict=True):
        if frozen["start"] != a["start"]:
            return None
        if a["conflict"] < GOAL <= a["regular"]:
            wanted.update(r["entry_at"] for d in frozen["dates"] for r in capacity["days"][d]
                          if r["entry_at"][11:16] >= "06:00" and r["entry_at"] not in known)
    idx = read("quote_index")["days"]
    major = Major()
    for d in read("base_recent_scope")["warmup"]:
        major.scan(get_day(d, idx))
    entries = {t["entry"]: t for t in read("base_recent_trades")}
    plans = read("base_recent_plans")
    rows = []
    for d, day in sessions().items():
        slow = major.scan(day)
        base = prepare(day, plans[d])
        pos = int(day.times[base[0][0]] < 360)
        start = base[pos][0]-1
        small = stream(day, start, step(day, start))
        q = day.q
        for tr in base[pos:]:
            k, side = tr[:2]
            key = q.stamps[k]
            if key not in wanted:
                continue
            t = entries[key]
            end = q.stamps.index(t["exit"])
            early = direction(small[k-1]) == -side and day.times[k]-day.times[k-1] == 1
            new = opposite(small, day.times, (k, side, None, None, end))
            row = dict(entry=key, side=side, net=t["pnl"], inherited=bool(early))
            if early:
                row["initial"] = direction(slow[k-1])*side
            if new is not None:
                j = new-1
                view = prefix(day, new)
                if stream(view, start, step(view, start))[j] != small[j]:
                    return None
                row.update(signal=q.stamps[j], relation=direction(slow[j])*side,
                           mark=int(tr[7][j-k]), launch=small[j][1], level=small[j][2])
                if row["relation"] == 0 and row["mark"] > 0:
                    row["path"] = recovery(day, tr, j, end, row["launch"], row["level"])
            rows.append(row)
    if {r["entry"] for r in rows} != wanted:
        return None
    print("Origin", Counter((r["inherited"], "signal" in r) for r in rows))
    print("Fresh", Counter((r["relation"], r["mark"] > 0) for r in rows if "signal" in r))
    print("Recovery", Counter(("recovered" in r["path"], r["path"]["outcome"])
                              for r in rows if "path" in r))
    return rows


def run():
    result = attribution()
    rows = uncovered()
    if not result or not rows:
        return None
    return write("trend_audit_recent_0_details", dict(period=PERIOD, **result, uncovered=rows))


if __name__ == "__main__":
    print(run())
