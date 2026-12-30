"""Price-only paths through an old low and the high that preceded the next break.

Prices are integer cents. Negative direction mirrors a broken high. No orders.
"""
from collections import Counter, defaultdict, deque
from multiprocessing import Pool

from .m1_clock_replay import PERIODS
from .m1_cost_turns import segments
from .m1_directional import changes, threshold
from .m1_fixed_clock import read, write
from .m1_market import FILES, get_day
from .m1_setup import span


def breaks(c, unit):
    """One fresh break per adjacent pair while those are the latest confirmed turns."""
    turns = iter(changes(c, unit))
    pending = next(turns, None)
    prior = pair = None
    for j, price in enumerate(c):
        if pending and pending[1] == j:
            pair = (prior[0], pending[0], pending[1], prior[2]) if prior else None
            prior, pending = pending, next(turns, None)
        if pair and pair[3]*(price-c[pair[0]]) < 0:
            yield (*pair, j)
            pair = None


def path(c, setup):
    """The floor freezes at the first strict reclaim. Path type freezes at the old peak."""
    lo, hi, known, side, b = setup
    level, top = c[lo], c[hi]
    x = dict(lo=lo, hi=hi, known=known, side=side, b=b, width=side*(top-level))
    bottom = b
    for j in range(b+1, len(c)):
        if side*(c[j]-level) > 0:
            x.update(r=j, floor=bottom)
            break
        if side*(c[j]-c[bottom]) < 0:
            bottom = j
    if "r" not in x:
        return x
    for j in range(x["r"], len(c)):
        if side*(c[j]-top) > 0:
            x.update(h=j, kind="new_extreme" if "lower" in x else
                     "retest" if "lost" in x else "intact")
            break
        if side*(c[j]-level) < 0:
            x.setdefault("lost", j)
        if side*(c[j]-c[bottom]) < 0:
            x.setdefault("lower", j)
    return x


def race(c, side, start, distance, limit):
    for j in range(start+1, len(c)):
        move = side*(c[j]-c[start])
        if abs(move) >= distance:
            return ("back" if move > 0 else "onward", j)
    return limit, len(c)-1


def reveal(c, x, unit, limit):
    """Start new symmetric measurements at each observed close, never at a past pivot."""
    s = x["side"]
    out = {}
    for name in ("b", "r", "h"):
        if name not in x:
            break
        out[name] = race(c, s, x[name], unit, limit)
        out[name+"_width"] = race(c, s, x[name], x["width"], limit)
    if "r" in x:
        r = x["r"]
        up = s*(c[x["hi"]]-c[r])
        down = s*(c[r]-c[x["floor"]])
        out["near"] = ("already" if up < 0 else "top" if up < down else
                       "bottom" if down < up else "tie")
        if up >= 0:
            out["same"] = race(c, s, r, min(up, down)+1, limit)
        out["edge"] = (("onward", x["lower"]) if "lower" in x else
                       ("back", x["h"]) if "h" in x else (limit, len(c)-1))
    return out


def daily(day, unit):
    events = []
    for a, z in segments(day):
        c = day.q.close[a:z].tolist()
        limit = "gap" if z < day.cutoff else "cutoff"
        for setup in breaks(c, unit):
            x = path(c, setup)
            b = x["b"]
            if list(breaks(c[:b+1], unit))[-1] != setup:
                return None
            for phase in ("b", "r", "h"):
                if phase not in x:
                    continue
                j = x[phase]
                found = path(c[:j+1], setup)
                keys = {"b": ("lo", "hi", "known", "side", "b", "width"),
                        "r": ("r", "floor"), "h": tuple(x)}[phase]
                if any(found.get(k) != x[k] for k in keys):
                    return None
            out = reveal(c, x, unit, limit)
            if "r" in x and x["r"] == x.get("h") and out["near"] != "already":
                return None
            def point(j):
                return [day.q.stamps[a+j], c[j]]
            data = {key: point(x[key]) for key in
                    ("lo", "hi", "known", "b", "floor", "r", "lost", "lower", "h") if key in x}
            outcomes = {key: [v[0], *point(v[1])] for key, v in out.items() if key != "near"}
            events.append(dict(date=day.date, side=x["side"], unit=unit, width=x["width"],
                               limit=limit, kind=x.get("kind"), near=out.get("near"),
                               points=data, outcomes=outcomes))
    return events


def aggregate(rows):
    out = defaultdict(Counter)
    for r in rows:
        o, p = r["outcomes"], r["points"]
        out["b"][o["b"][0]] += 1
        if "r" not in p:
            out["no_r"][r["limit"]] += 1
            continue
        out["r"][o["r"][0]] += 1
        out["r_width"][o["r_width"][0]] += 1
        out["edge"][o["edge"][0]] += 1
        for k in ("edge", "same", "r", "r_width"):
            if k in o:
                out[r["near"]+"_"+k][o[k][0]] += 1
        if "h" not in p:
            out["no_h"][r["limit"]] += 1
            continue
        out["h"][o["h"][0]] += 1
        out["h_width"][o["h_width"][0]] += 1
        for t in ("h", "h_width"):
            out[r["kind"]+"_"+t][o[t][0]] += 1
            out[str(r["side"])+"_"+r["kind"]+"_"+t][o[t][0]] += 1
        out["types"][r["kind"]] += 1
    return out


def distinct(rows, stage, first=False):
    """Latest originating break wins a simultaneous tie, never select on the future."""
    chosen = {}
    for row in rows:
        p = row["points"]
        if stage in p:
            chosen[p[stage][0]] = row
    ordered = [chosen[k] for k in sorted(chosen)]
    if not first:
        return ordered
    by_day = {}
    for row in ordered:
        by_day.setdefault(row["date"], row)
    return list(by_day.values())


def compare(a, b, stage):
    """Match on the visible path up to the stage and only reveal outcomes afterwards."""
    def features(r):
        p, s = r["points"], r["side"]
        v = [r["unit"], r["width"], s*(p["lo"][1]-p["b"][1])]
        if stage in ("r", "h"):
            v += [s*(p["lo"][1]-p["floor"][1]), s*(p["r"][1]-p["lo"][1])]
        if stage == "h":
            v += [s*(p["h"][1]-p["hi"][1])]
        return v
    return sum(abs(u-v) for u, v in zip(features(a), features(b), strict=True))


def examples(rows, stage):
    """Nearest different-day pair closing at exactly the same price, per contrast."""
    buckets = defaultdict(list)
    best = {}
    for r in rows:
        p = r["points"]
        group = r["kind"] if stage == "h" else r["near"]
        key = r["side"], p[stage][1]
        for other, previous in buckets[key]:
            if r["date"] == previous["date"]:
                continue
            tag = (r["side"], *sorted((group, other)))
            score = (compare(r, previous, stage), previous["points"]["b"][0], p["b"][0])
            if tag not in best or score < best[tag]:
                best[tag] = score
        buckets[key].append((group, r))
    return [dict(groups=k, score=v[0], first=v[1], second=v[2]) for k, v in sorted(best.items())]


def extract(args):
    period, warmup, start, end = args
    idx = read("quote_index")
    if idx["files"] != [[p.name, p.stat().st_size, p.stat().st_mtime_ns] for p in FILES]:
        return None
    scale = read(f"base_{period}_scale")
    history, events = deque(maxlen=20), []
    for d in sorted(idx["days"]):
        if not warmup <= d < end:
            continue
        day = get_day(d, idx["days"])
        if d >= start:
            unit = threshold(history)
            if len(history) != 20 or scale[d]["unit"] != unit:
                return None
            rows = daily(day, unit)
            if rows is None:
                print("Truncation mismatch", d, flush=True)
                return None
            events.extend(rows)
        history.append(span(day))
    name = "swing_route_"+period
    write(name+"_paths", events)
    counts = dict(all=aggregate(events))
    pairs = {}
    for stage in ("b", "r", "h"):
        pool = distinct(events, stage)
        counts[stage] = aggregate(pool)
        counts[stage+"_day"] = aggregate(distinct(events, stage, True))
        if stage != "b":
            pairs[stage] = examples(pool, stage)
    write(name+"_review", dict(counts=counts, pairs=pairs))
    return period, len(events), counts["h"]["types"]


if __name__ == "__main__":
    with Pool(2) as pool:
        print(pool.map(extract, PERIODS))
