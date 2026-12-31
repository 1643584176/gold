"""Compare remaining price distances after the second observed return. No orders."""
from collections import Counter
from statistics import mean, median

import numpy as np

from .m1_fixed_clock import read, write
from .m1_quote_arrival_review import race
from .m1_quote_repeat import FROZEN, LIMITS
from .m1_recent import PERIOD
from .m1_recent_quotes import sessions


def observe(day, r, width):
    """Use equal distances within a pair, measured from each next open."""
    hit = race(day, dict(r, unit=width))
    if hit is None:
        return hit
    k, s = r["j"]+1, r["side"]
    q = day.q
    if "direction" not in hit:
        # Mark unresolved observations at the final contiguous open only.
        end = min(day.cutoff, len(q.op)-1)
        gap = np.flatnonzero(np.diff(day.times[k:end+1]) != 1)
        i = k+int(gap[0]) if gap.size else end
        hit["marked2"] = s*(2*int(q.op[i])+int(q.spread[i-1])-hit["center2"])
        hit["last"] = q.stamps[i]
        return hit
    i = k+hit["waited"]
    # Remaining displacement at the first available opening quote. Purely descriptive.
    hit["along2"] = s*hit["next2"]
    hit["marked2"] = hit["along2"]
    hit["cost2"] = int(q.spread[k-1])+int(q.spread[i-1])+80
    hit["width"] = width
    if "peak2" in r:
        hit["from_extreme2"] = s*(hit["center2"]-2*int(q.close[r["peak2"]])-int(q.spread[r["peak2"]]))
    return hit


def side_stats(items):
    v = [a for a in items if "direction" in a]
    result = dict(counts=Counter(a["outcome"] for a in items), n=len(items),
                  confirmed=Counter(a["outcome"] for a in v if a["remains"]))
    if items:
        result["marked"] = mean(a["marked2"] for a in items)/2
    if v:
        result.update(move=mean(a["along2"] for a in v)/2,
                      cost=mean(a["cost2"] for a in v)/2,
                      distance=median(a["width"] for a in v), wait=median(a["waited"] for a in v))
        if "from_extreme2" in v[0]:
            result["moved"] = median(a["from_extreme2"] for a in v)/2
    return result


def summary(pairs):
    result = {name: side_stats([p[name] for p in pairs]) for name in ("beyond", "short")}
    valid = [p for p in pairs if all("direction" in p[k] for k in ("beyond", "short"))]
    result["joint"] = Counter((p["beyond"]["outcome"]+"/"+p["short"]["outcome"]) for p in valid)
    if valid:
        result["difference"] = mean(p["beyond"]["along2"]-p["short"]["along2"] for p in valid)/2
    return result


def daily_control(data, days):
    """Keep each day's first event including dates excluded by the matching process."""
    matched = {p[k] for p in data["pairs"]["daily"] for k in ("short", "beyond")}
    results, details = {}, {}
    for multiple in (1, 2):
        items = {}
        for stamp in data["first"]:
            r = data["rows"][stamp]
            t = observe(days[r["day"]], r, multiple*r["unit"])
            if t is None:
                return None
            group = "beyond" if r["outside"] else r["kind"]
            items[stamp] = dict(t, group=group, matched=stamp in matched)
        details[multiple] = items
        for year in ("", "2025", "2026"):
            block = [v for k, v in items.items() if k.startswith(year)]
            for label, subset in (("all", block), ("paired", [v for v in block if v["matched"]]),
                                  ("other", [v for v in block if not v["matched"]])):
                results[f"{multiple}_{year or 'both'}_{label}"] = {
                    g: side_stats([v for v in subset if v["group"] == g])
                    for g in ("short", "beyond", "equal")}
    return dict(stats=results, details=details)


def run():
    d, days = read(FROZEN), sessions()
    if tuple(d["period"]) != PERIOD or d["limits"] != LIMITS:
        return None
    all_results, details = {}, {}
    rows = d["rows"]
    for label, pairs in d["pairs"].items():
        for multiple in (1, 2):
            key = label+str(multiple)
            seen, tests = set(), []
            for p in pairs:
                a, b = rows[p["beyond"]], rows[p["short"]]
                if (a["side"] != b["side"] or a["day"] == b["day"] or b["kind"] != "short"
                        or a["kind"] not in ("single", "multiple")):
                    return None
                width = multiple*min(a["unit"], b["unit"])
                test = dict(pair=p, year=a["day"][:4], side=a["side"])
                for name, r in (("beyond", a), ("short", b)):
                    if r["stamp"] in seen:
                        return None
                    seen.add(r["stamp"])
                    test[name] = observe(days[r["day"]], r, width)
                    if test[name] is None:
                        return None
                tests.append(test)
            all_results[key] = {y or "all": summary([t for t in tests if t["year"].startswith(y)])
                                for y in ("", "2025", "2026")}
            details[key] = tests
    daily = daily_control(d, days)
    if daily is None:
        return None
    return write("quote_repeat_review_recent", dict(period=PERIOD, stats=all_results, details=details,
                                                    daily=daily))


if __name__ == "__main__":
    print(run())
