"""Reconcile the same events, actual participation and sensitivity to single fills."""
from collections import Counter

from .m1_excursion_review import omit
from .m1_fixed_clock import read, write
from .m1_layer_departure import policy
from .m1_prior_excursion import NAME, MODES, STAGES, paths, scan, variants


def rebuild(day, events):
    rows = [variants(r) for r in scan(day)]
    expected = {day.q.stamps[r["first"]]: dict(
        r, opens={m: day.q.stamps[r[m]] for m in STAGES if m in r}) for r in rows}
    if events != expected:
        return None
    return paths(rows)


def breakdown(events, attempts, stage):
    counts, by_state, by_end, early = Counter(), {}, {}, {}
    for stamp, attempt in attempts.items():
        row = events[stamp]
        counts[attempt["access"]] += 1
        if attempt["access"] != "filled":
            continue
        for target, key in ((by_state, row["state"]), (by_end, row["end"]),
                            (early, "direct" if row[stage] == row["first"] else "wait")):
            bucket = target.setdefault(key, Counter())
            bucket["count"] += 1
            bucket["net"] += attempt["pnl"]
    return dict(access=counts, state=by_state, end=by_end, timing=early)


def pair_effects(immediate, delayed):
    """Split the realized difference of matched 20 oz entries into price and exit effects."""
    first, wait = ({k: t for k, t in attempts.items() if t["access"] == "filled"}
                   for attempts in (immediate, delayed))
    matched = {}
    for k in sorted(first.keys() & wait.keys()):
        early, late = first[k], wait[k]
        if not late["same"] or late["early_pnl"] != early["pnl"]:
            return None
        delta = late["pnl"]-early["pnl"]
        entry = -20*late["price_cost"]
        matched[k] = dict(entry=entry, exit=delta-entry, delta=delta)
    return dict(matched=matched,
                missed={k: first[k]["pnl"] for k in sorted(first.keys()-wait.keys())},
                new={k: wait[k]["pnl"] for k in sorted(wait.keys()-first.keys())})


def summarize(name=NAME, modes=MODES, *, switches=False):
    events = {k: v for d in read(name+"events").values() for k, v in d["events"].items()}
    audit, summary, omissions = (read(name+k) for k in ("audit", "summary", "omissions"))
    review, pairs = {}, {}
    for m in modes[1:]:
        row = breakdown(events, audit[m]["attempts"], policy(m))
        samples = omissions[m]
        main = summary[m+"-0-0"]
        if not len(samples) == audit[m]["actual"] == row["access"]["filled"]:
            return None
        row["passes"] = Counter(t["passed"] for t in samples.values())
        row["changed"] = {k: (t["passed"], t["net"]-main["net"]) for k, t in samples.items()
                          if t["passed"] != main["passed"]}
        row["worst_net"] = min(t["net"] for t in samples.values())
        row["best_net"] = max(t["net"] for t in samples.values())
        review[m] = row
        if m.endswith("pullback_hold") or (switches and not m.endswith("first_hold")):
            first = m.removesuffix("_hold").rpartition("_")[0]
            first = (first+"_" if first else "")+"first_hold"
            pairs[m] = pair_effects(audit[first]["attempts"], audit[m]["attempts"])
            if pairs[m] is None:
                return None
    write(name+"pairs", pairs)
    return write(name+"review", review)


def run():
    if omit(NAME, MODES, rebuild):
        return summarize()
    return None


if __name__ == "__main__":
    print(run())
