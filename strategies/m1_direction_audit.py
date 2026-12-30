"""Post-replay diagnostics. Nothing here selects trades or reads hindsight dates."""
from collections import Counter, defaultdict
from itertools import groupby

import numpy as np

from .m1_accounts import TARGET
from .m1_direction_choice import MODELS, score
from .m1_entry_payoff import separation
from .m1_fixed_clock import read, write
from .m1_market import FILES, get_day
from .m1_recover31 import paired


def panel(rows):
    """Pair dates within years by strict relative profitability. Ignore equal P&Ls in AUC."""
    result = score(rows)
    # The shared rank test compares cash > risk against cash < -risk.
    ranked = [dict(bar=r["date"], cash=r["delta"], risk=0,
                   predictions={"net": {"choice": r["predicted"]}}) for r in rows]
    result["ranking"] = separation(ranked, "choice")
    result["ties"] = sum(r["delta"] == 0 for r in rows)
    result["prefer_inverse"] = sum(r["delta"] > 0 for r in rows)
    result["better_first_and_day"] = sum(r["first_delta"] > 0 and r["delta"] > 0 for r in rows)
    result["lost_lead"] = sum(r["first_delta"] > 0 >= r["delta"] for r in rows)
    result["gained_lead"] = sum(r["first_delta"] <= 0 < r["delta"] for r in rows)
    result["max_prediction"] = max(r["predicted"] for r in rows)
    result["realized"] = paired({}, {r["date"]: r["actual_delta"] for r in rows})
    return result


def errors(left, right):
    """Paired whole-month resampling of daily squared prediction errors, in cents."""
    sums = []
    for _, group in groupby(left, lambda d: d[:7]):
        dates = list(group)
        sums.append([len(dates), *(sum((rows[d][key]-left[d]["delta"])**2 for d in dates)
                                    for rows, key in ((left, "mean"), (left, "predicted"),
                                                      (right, "predicted")))])
    indices = np.random.default_rng(20261230).integers(len(sums), size=(5000, len(sums)))
    n, mean, simple, full = np.asarray(sums)[indices].sum(axis=1).T
    return {key: np.quantile(np.sqrt(a/n)-np.sqrt(b/n), [.025, .975]).tolist()
            for key, a, b in (("range_mean", simple, mean), ("context_range", full, simple))}


def check_fill(day, indices, fill):
    """Reprice an actual default regular order directly from M1, including stop gaps."""
    q, side, stop = day.q, fill["side"], fill["stop"]
    i = indices[fill["entry"]]
    entry = int(q.op[i])+(int(q.spread[i-1]) if side > 0 else 0)+side*10
    balance = fill["balance"]-fill["pnl"]
    for j in range(i, day.cutoff+1):
        spread = int(q.spread[j-1]) if side < 0 else 0
        price = int(q.op[j])+spread
        if j == day.cutoff:
            break
        adverse = int(q.low[j] if side > 0 else q.high[j])+spread
        if side*(adverse-stop) <= 0:
            if side*(price-stop) > 0:
                price = stop
            break
        close = int(q.close[j])+(int(q.spread[j]) if side < 0 else 0)
        if balance+20*(side*(close-entry)-30) >= TARGET:
            j += 1
            price = int(q.op[j])+(int(q.spread[j-1]) if side < 0 else 0)
            break
    paid = price-side*10
    return (entry, q.stamps[j], paid, 20*(side*(paid-entry)-20)) == (
        fill["price"], fill["exit"], fill["fill"], fill["pnl"])


def audit(period, mode, index):
    name = f"choice_{mode}_{period}"
    rows = read(name+"_audit")["observations"]
    ref = "base_"+period
    plans = read(ref+"_plans")
    books = read(name+"_books")
    original = read(ref+"_books")
    stats = read(name+"_summary")["stats"]
    baseline = read(ref+"_summary")["stats"]
    counts = Counter()
    fills = defaultdict(list)
    for t in read(name+"_trades"):
        fills[t["entry"][:10]].append(t)
    for d, r in rows.items():
        regular = [t for t in fills[d] if t["entry"] >= r["entry"] and t["ounces"] == 20]
        changed = bool(regular and regular[0]["side"] != r["side"])
        if changed != r["actual"] or (changed and not r["switch"]):
            return None
        if not changed:
            continue
        day = get_day(d, index)
        indices = {t: i for i, t in enumerate(day.q.stamps)}
        plan = plans[d].get("both", plans[d]["base"])
        original_side = {t[0]: t[2] for t in plan}
        last = None
        for t in regular:
            if (original_side.get(t["entry"]) != -t["side"]
                    or (last and last >= t["entry"]) or not check_fill(day, indices, t)):
                print("Invalid mirrored trade", name, t)
                return None
            last = t["exit"]
            counts["fills"] += 1
        counts["days"] += 1
    for key, book in books.items():
        for micro in book[3]:
            r = rows[micro["entry"][:10]]
            if (micro["entry"], micro["side"]) != (r["entry"], r["side"]):
                print("Micro signal mismatch", name, key, micro)
                return None
        counts["improved_passes"] += int(stats[key]["passed"] > baseline[key]["passed"])
        counts["same_passes"] += int(stats[key]["passed"] == baseline[key]["passed"])
        counts["improved_net"] += int(stats[key]["net"] > baseline[key]["net"])
        counts["same_account_dates_and_status"] += int(
            [a[:3] for a in book[0]] == [a[:3] for a in original[key][0]])
    sample = [r for r in rows.values() if r["predicted"] is not None]
    parts = dict(evaluated=panel(sample))
    if period == "main":
        parts["through_2024"] = panel([r for r in sample if r["date"] < "2025"])
        parts["last_two"] = panel([r for r in sample if r["date"] >= "2025"])
    print(name, counts, flush=True)
    return dict(checks=counts, panels=parts)


def run():
    index = read("quote_index")
    if index["files"] != [[p.name, p.stat().st_size, p.stat().st_mtime_ns] for p in FILES]:
        return None
    results = {}
    for period in ("early", "main"):
        for mode in MODELS:
            result = audit(period, mode, index["days"])
            if not result:
                return None
            results[mode+"_"+period] = result
    left, right = [read(f"choice_{m}_main_audit")["observations"] for m in MODELS]
    if list(left) != list(right) or any(
            (left[d]["delta"], left[d]["mean"]) != (right[d]["delta"], right[d]["mean"])
            for d in left):
        return None
    results["intervals"] = errors(left, right)
    return write("direction_audit", results)


if __name__ == "__main__":
    print(run())
