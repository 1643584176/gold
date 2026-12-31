"""Check same-direction gate decisions against actual fills and single-veto counterfactuals."""
from collections import Counter
import json

from .m1_accounts import INITIAL, TARGET, defensive, reset_if_due
from .m1_approach_review import rebuild
from .m1_bollinger_replay import CachedBook
from .m1_excursion_review import omit
from .m1_execution import costlier
from .m1_fixed_clock import read, write
from .m1_idle_swing import prepare
from .m1_layer_ascent import compare
from .m1_layer_departure import policy
from .m1_lot_size import SizeBook, summary
from .m1_market import parse_start
from .m1_prior_excursion import band
from .m1_profit_zone_review import effects, verify
from .m1_recent_quotes import sessions
from .m1_reentry_gate import CONTROLS, COSTS, MODES, NAME, PERIOD, SOURCE, Reentries, signals
from .m1_shift_timing import checked


def recover(day, events):
    if rebuild(day, events) is not None:
        return signals(events)
    return None


def realized(day, info, m, cost, orders):
    """Remove decisions made only on paper when a different exit or target ended trading."""
    q = day.q
    checks = info["cost_checks"][f"{m}_{cost}"] if cost else info["plans"][m]["checks"]
    results = {}
    for stamp, row in checks.items():
        start = q.stamps[row["start"]]
        prior = orders.get(start)
        if not prior or prior["ounces"] != 20 or prior["exit"] != q.stamps[row["end"]]:
            continue
        decision = info["protection"][start]["decisions"]["fixed_"+str(cost)]
        if prior["balance"]-prior["pnl"]+20*(decision["mark"]-cost) >= TARGET:
            continue
        side = row["side"]
        price = prior["price"]+side*(decision["boundary"]-cost+30)
        i, k = row["end"], row["order"]
        if (price != row["level"] or prior["side"] != side or q.stamps[k] != stamp
                or any(start < key < stamp for key in orders)):
            return None
        values = q.close[i:k]+(q.spread[i:k] if side < 0 else 0)
        restored = next((i+j+1 for j, x in enumerate(values) if (int(x)-price)*side >= 0), None)
        gap = any(day.times[j]-day.times[j-1] != 1 for j in range(i+1, k+1))
        expected = not gap and (row["first"] <= i if m.endswith("_cancel") else restored is None)
        if (row["recovered"] != (None if gap else restored) or row["reject"] != expected
                or expected == (stamp in orders)):
            return None
        results[stamp] = dict(row, prior=start, exited=q.stamps[i], origin=q.stamps[row["first"]-1],
                              close=int(values[-1]))
    return results


def validate():
    """Full independent account steps at every fee. Audit only gates reached by live orders."""
    data, logs, books, stats = (read(NAME+key) for key in ("events", "trades", "books", "summary"))
    bases = read("base_recent_plans")
    start = parse_start(PERIOD[2])
    active = {(m, c): SizeBook(start, 20, c, log=True) for m in MODES for c in COSTS}
    records = {f"{m}_{c}": {} for m, c in active if m not in CONTROLS}
    planner = Reentries(COSTS)
    count = 0
    for d, day in sessions().items():
        info = data[d]
        tested = verify(day, info)
        if tested is None:
            return None
        count += tested
        normal = planner(day, prepare(day, bases[d]), signals(info["events"]), MODES)
        if (normal is None or normal[0] != info["plans"] or planner.cost_checks != info["cost_checks"]
                or planner.evidence() != info["protection"]):
            return None
        now = parse_start(d)
        for (m, c), account in active.items():
            reset_if_due(account, now)
            guard = defensive(account, now) or account.finishing
            paths = normal[1][2 if guard else 0]
            seq = paths[m, c] if c and m != "base" else paths[m]
            cursor = len(account.log)
            if not account.step(day, now, tuple(costlier(t, c) for t in seq), {}):
                return None
            if m in CONTROLS or guard:
                continue
            checks = realized(day, info, m, c, {t["entry"]: t for t in account.log[cursor:]})
            if checks is None:
                return None
            records[f"{m}_{c}"].update(checks)
    for (m, c), account in active.items():
        account.finish(parse_start(day.last), "pending")
        ledger = [*account.record(), account.peaks, account.daily]
        key = f"{m}-0-{c}"
        if (not c and account.log != logs[m]) or account.skipped:
            return None
        if json.loads(json.dumps(ledger, default=int)) != books[key]:
            return None
        if any(stats[key][k] != v for k, v in json.loads(json.dumps(summary(account), default=int)).items()):
            return None
    write(NAME+"actual", records)
    return count


def waiver_trials():
    """Allow exactly one rejected signal. Rebuild later entries and accounts from that day."""
    data = read(NAME+"events")
    actual, ledgers, bases = read(NAME+"actual"), read(NAME+"books"), read("base_recent_plans")
    modes = tuple(m for m in MODES if m not in CONTROLS)
    start = parse_start(PERIOD[2])
    accounts = {m: {x: CachedBook(start, 20) for x in
                    [None]+[k for k, v in actual[m+"_0"].items() if v["reject"]]} for m in modes}
    planner = Reentries()
    outcomes = {m: {} for m in modes}
    for d, day in sessions().items():
        now = parse_start(d)
        paths = signals(data[d]["events"])
        base = prepare(day, bases[d])
        normal = planner(day, base, paths, ("base", *modes))
        if normal is None:
            return None
        for m in modes:
            caches = {True: {}, False: {}}
            for stamp, book in accounts[m].items():
                reset_if_due(book, now)
                guard = defensive(book, now) or book.finishing
                if stamp is not None and stamp[:10] == d:
                    if guard:
                        return None
                    k = actual[m+"_0"][stamp]["order"]
                    alternative = planner.controlled(day, base, paths[policy(m)], m, 0, allow=k)
                    if alternative is None or stamp not in alternative[2]["added"]:
                        return None
                    # Log just this day to ensure the waived instruction really traded.
                    book.log = []
                    if not book.step(day, now, alternative[0], {}):
                        return None
                    fill = next((t for t in book.log if t["entry"] == stamp), None)
                    if fill is None:
                        return None
                    outcomes[m][stamp] = dict(fill=fill, day=book.daily[d])
                    book.log = None
                elif not book.step(day, now, normal[1][2 if guard else 0][m], caches[guard]):
                    return None
    for m, group in accounts.items():
        for stamp, book in group.items():
            book.finish(parse_start(day.last), "pending")
            if stamp is None:
                ledger = [*book.record(), book.peaks, book.daily]
                if json.loads(json.dumps(ledger, default=int)) != ledgers[m+"-0-0"]:
                    return None
            else:
                if sum(book.daily.values()) != sum(r[3] for r in book.accounts):
                    return None
                outcomes[m][stamp].update(summary(book))
    return write(NAME+"waivers", outcomes)


def timeout_highs(accounts, fills):
    """Reconcile every close in ledger order, resetting the balance at each account."""
    cursor, rows = 0, []
    for start, end, status, profit, *_, count in accounts:
        balance = high = INITIAL
        for t in fills[cursor:cursor+count]:
            balance += t["pnl"]
            if balance != t["balance"] or not start <= t["entry"] <= t["exit"] <= end:
                return None
            high = max(high, balance)
        cursor += count
        if balance-INITIAL != profit:
            return None
        if status == "failed_timeout" and profit > 0:
            rows.append(dict(start=start, end=end, net=profit, highest_closed=high-INITIAL))
    return rows if cursor == len(fills) else None


def outside_state(prices, original, side):
    """Coverage only. The first close back inside is excluded from the new profile."""
    if len(prices) == 1:
        return "single"
    new = band(prices, original["width"])
    if new is None:
        return "unclear"
    if new["lower"] >= original["upper"]:
        return "separate" if side > 0 else "opposite"
    if new["upper"] <= original["lower"]:
        return "separate" if side < 0 else "opposite"
    return "overlap"


def diagnostics(data, logs, books, stats, actual):
    peaks = {}
    for m in MODES:
        key = m+"-0-0"
        rows = timeout_highs(books[key][0], logs[m])
        if rows is None or len(rows) != stats[key]["positive_timeouts"]:
            return None
        peaks[m] = rows
    modes = ("weave_apart", "solo_weave_apart")
    counts = {k: Counter() for k in ("signals", *modes)}
    for d, day in sessions().items():
        for r in data[d]["events"].values():
            if "weave" not in r or r["weave"] == r["first"]:
                continue
            k, i = r["weave"], r["first"]-1
            stamp = day.q.stamps[k]
            if (stamp != r["opens"]["weave"] or k != r["pullback"] or k <= i+1
                    or day.times[k]-day.times[i] != k-i):
                return None
            state = outside_state(day.q.close[i:k-1], r["band"], r["side"])
            counts["signals"][state] += 1
            for m in modes:
                if stamp in actual[m]:
                    counts[m][state] += 1
    return write(NAME+"diagnostics", dict(positive_timeouts=peaks, return_coverage=counts))


def audit():
    data, logs, books, wins, stats, records = (read(NAME+key) for key in
        ("events", "trades", "books", "windows", "summary", "actual"))
    actual = {m: checked(logs[m], data, m) for m in MODES[1:]}
    if not all(actual.values()) or not diagnostics(data, logs, books, stats, actual):
        return None
    results = {}
    for m, orders in actual.items():
        control = m.rsplit("_", 1)[0]+"_apart"
        diff = stats[m+"-0-0"]["net"]-stats[control+"-0-0"]["net"]
        change = effects(actual[control], orders, {}, diff)
        if change is None:
            return None
        vetoes = {k for k, t in records.get(m+"_0", {}).items() if t["reject"]}
        direct = {k: v for k, v in change["lost"].items() if k in vetoes}
        results[m] = dict(actual=len(orders), eligible=sum(len(r["plans"][m]["eligible"]) for r in data.values()),
                          control=control, delta=diff, blocked=len(vetoes), direct=direct, effects=change,
                          vs_previous=compare(books, wins, control, m), vs_base=compare(books, wins, "base", m))
    return write(NAME+"audit", results)


def sensitivity():
    current, previous = read(NAME+"omissions"), read(SOURCE+"omissions")
    if any(current[m] != previous[m] for m in CONTROLS[1:]):
        return None
    audit_rows = read(NAME+"audit")
    results = {}
    for m, outcomes in current.items():
        if len(outcomes) != audit_rows[m]["actual"]:
            return None
        results[m] = dict(passes=Counter(t["passed"] for t in outcomes.values()),
                          lowest=min(t["net"] for t in outcomes.values()),
                          highest=max(t["net"] for t in outcomes.values()))
    return write(NAME+"review", results)


def run():
    if validate() is None or not audit() or not waiver_trials():
        return None
    if not omit(NAME, MODES, recover, build_routes=Reentries()):
        return None
    return sensitivity()


if __name__ == "__main__":
    print(run())
