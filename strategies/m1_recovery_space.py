"""Hindsight only. Measure the account shortfall reachable by overlapping recovered swings."""
from bisect import bisect_left
from collections import Counter, defaultdict
from statistics import median

import numpy as np

from .m1_accounts import defensive, limited
from .m1_directional import changes
from .m1_execution import cut, net, order, valid
from .m1_hold_reachable import dates_for, suffix
from .m1_hold_value import potential, read
from .m1_idle_swing import SOURCE, prepare
from .m1_lot_size import SizeBook
from .m1_market import get_day, parse_start, quote_index, save
from .m1_swing_sides import passage


GOAL = 1_000_000


def schedules(legs):
    """Best settled cents at each exact count. Entry and exit minutes are occupied."""
    ordered = sorted(legs, key=lambda t: t["exit"])
    ends = [t["exit"] for t in ordered]
    table = [[(0, ())]]
    for n, t in enumerate(ordered):
        row = table[-1].copy()
        before = bisect_left(ends, t["entry"], 0, n)
        for count, (value, path) in enumerate(table[before], 1):
            cash = value+t["pnl"], path+(t["entry"],)
            if count == len(row):
                row.append(cash)
            else:
                row[count] = max(row[count], cash)
        table.append(row)
    return table[-1]


def frontier(legs):
    return [amount for amount, path in schedules(legs)]


def capacity(legs, existing=0):
    amounts = frontier(legs)
    return dict(best=max(amounts), count=amounts.index(max(amounts)),
                needed=next((n for n, v in enumerate(amounts) if v+existing >= GOAL), None))


def conflict(trade, base):
    k, d, _, _, j = trade[:5]
    for t in base:
        if t[0] <= k <= t[4]:
            return "same" if t[1] == d else "opposite"
        if k < t[0] <= j:
            return "later"
    return "free"


def residual(day, tr, turn, hit, edge, status):
    """Paired marks on the same hypothetical position. Stop measuring at a quote hole."""
    k = turn+1
    z = hit+1 if hit is not None else edge
    later = tr if tr[4] < z else cut(tr, z)
    now = cut(tr, k)
    stamps = day.q.stamps
    return dict(entry=stamps[tr[0]], turn=stamps[turn], side=tr[1], status=status,
                immediate=net(now), later=net(later), delta=net(later)-net(now),
                immediate_exit=stamps[k], later_exit=stamps[later[4]],
                gap=bool(day.times[later[4]]-day.times[later[4]-1] != 1))


def observe(day, base, frozen, unit, sample=None):
    """Reconstruct every launch and first reversal, including failed and censored cases."""
    q, end, t = day.q, day.cutoff, day.times
    edges = [0, *(np.flatnonzero(np.diff(t[:end]) != 1)+1).tolist(), end]
    rows, checks = [], 0
    totals = Counter()
    for start, stop in zip(edges, edges[1:]):
        reason = "gap" if stop < end else "cutoff"
        for pivot, b, side in changes(q.close[start:stop], unit):
            i = start+b
            old = frozen[q.stamps[i]]
            path, hit = passage(q.op[:stop], q.close[:stop], i, side, unit, reason)
            if (old["side"], old["path"], old["hit"]) != (
                    side, path, q.stamps[hit] if hit is not None else None):
                return None
            checks += 1
            k = i+1
            if k >= stop:
                if old["end"] != reason:
                    return None
                continue
            series = side*q.close[i:stop]
            turns = np.flatnonzero(np.maximum.accumulate(series)-series >= unit)
            turn = i+int(turns[0]) if turns.size else stop
            if old["end"] != "reversal":
                if path == "same" and (old["end"] != "target" or turn <= hit):
                    return None
                continue
            if turn == stop or (path == "same" and turn >= hit):
                return None
            # Replaying through just the two confirmation closes must give these events.
            if list(changes(q.close[start:i+1], unit))[-1] != (pivot, b, side):
                return None
            if list(changes(q.close[start:turn+1], unit))[-1][1:] != (turn-start, -side):
                return None
            tr = order(day, k, side)
            if not valid(tr):
                status = "invalid"
            elif tr[4] <= turn:
                status = "stopped_by_turn"
            elif hit is not None and hit <= turn:
                status = "resolved_by_turn"
            elif tr[4] < stop and (hit is None or tr[4] <= hit):
                status = "stop"
            else:
                status = path
            totals[status] += 1
            if sample is not None and status in ("same", "stop", "opposite", "cutoff", "gap"):
                sample.append(residual(day, tr, turn, hit, stop, status))
            if path != "same":
                continue
            z = hit+1
            if status == "same":
                tr = cut(tr, z)
            rows.append(dict(bar=q.stamps[i], entry=q.stamps[k], side=side, unit=unit,
                             turn=q.stamps[turn], hit=q.stamps[hit], stop=tr[3],
                             exit=q.stamps[tr[4]], pnl=net(tr) if valid(tr) else 0,
                             gap=bool(t[z]-t[hit] != 1), outcome=status, group=conflict(tr, base)))
    if checks != len(frozen):
        return None
    return rows, totals


def ceiling(day, base, free):
    """Loose bound including target marks. Free trades may not replace an original."""
    guard = potential(limited(day, base))
    before = [(t[0], t[4], net(t), int(t[7].max(initial=0))) for t in base]
    peak = guard[1]
    # At a check, all earlier original orders remain mandatory, all earlier additions optional.
    for k, _, amount, mark in before+[(r["start"], r["finish"], r["pnl"], r["mark"]) for r in free]:
        cash = sum(v for _, j, v, _ in before if j < k)
        cash += max(frontier([r for r in free if r["finish"] < k]))
        peak = max(peak, cash+max(amount, mark))
    return dict(best=max(guard[0], sum(t[2] for t in before)+max(frontier(free))), peak=peak)


def possible_starts(study):
    """For unguarded timeout paths, check the minimum number before a first target test.

    Every addition here settles positive, so defense cannot activate before the
    first target check unless the unmodified plan would already activate it.
    """
    plans, index = read(SOURCE.stem), quote_index()
    available = defaultdict(list)
    for r in study["rows"]:
        if r["group"] == "free" and r["outcome"] == "same" and r["pnl"] > 0:
            available[r["entry"][:10]].append(r)
    checks = {}
    for account in study["accounts"]:
        if account["bound"] < GOAL:
            continue
        start = account["start"]
        sessions, required, optional = [], [], []
        cash = 0
        for date in dates_for(start, plans):
            day = get_day(date, index)
            if cash <= -200000:
                print("Guarded account needs a separate bound", start)
                return None
            base = prepare(day, plans[date])
            cash += sum(map(net, base))
            ids = {s: i for i, s in enumerate(day.q.stamps)}
            extra = {}
            for r in available[date]:
                k, j = ids[r["entry"]], ids[r["exit"]]
                extra[r["entry"]] = cut(order(day, k, r["side"]), j)
            sessions.append((day, base, extra))
            for orders, dest in ((base, required), (extra.values(), optional)):
                for t in orders:
                    dest.append(dict(entry=day.q.stamps[t[0]], exit=day.q.stamps[t[4]],
                                     pnl=net(t), mark=int(t[7].max(initial=0))))
        if cash != account["net"]:
            return None
        options = []
        for current in required+optional:
            entry = current["entry"]
            prior = sum(t["pnl"] for t in required if t["exit"] < entry)
            peak = max(current["mark"], current["pnl"])
            last = (entry,) if current in optional else ()
            for value, path in schedules([r for r in optional if r["exit"] < entry]):
                if prior+value+peak >= GOAL:
                    options.append(path+last)
        if not options:
            checks[start] = dict(lower=None)
            continue
        lower = min(map(len, options))
        checks[start] = dict(lower=lower)
        for path in sorted(set(options), key=lambda p: (len(p), p)):
            book = SizeBook(parse_start(start), 20, log=True)
            for day, base, extra in sessions:
                now = parse_start(day.date)
                additions = [tr for s, tr in extra.items() if s in path]
                seq = tuple(sorted((*base, *additions), key=lambda t: t[0]))
                if any(a[4] >= b[0] for a, b in zip(seq, seq[1:])):
                    return None
                if defensive(book, now):
                    seq = limited(day, base)
                elif book.finishing:
                    seq = base
                if not book.step(day, now, seq, {}):
                    return None
                if book.accounts:
                    executed = [t["entry"] for t in book.log if t["entry"] in path]
                    checks[start].update(chosen=executed, result=book.accounts[0],
                                         days=book.counts[0], fills=book.log, worst=book.worst,
                                         gaps=book.gaps, crossings=book.crossings)
                    break
            if book.accounts:
                break
    return checks


def paired_summary(rows):
    """Resample months, keeping all overlapping observations in each month together."""
    months = defaultdict(list)
    for r in rows:
        months[r["entry"][:7]].append(r["delta"])
    n = len(months)
    weights = np.random.default_rng(20261229).multinomial(n, np.full(n, 1/n), size=10000)
    totals = weights @ np.array([sum(v) for v in months.values()])
    sizes = weights @ np.array([len(v) for v in months.values()])
    return dict(count=len(rows), median=median(r["delta"] for r in rows),
                immediate=sum(r["immediate"] for r in rows)/len(rows),
                later=sum(r["later"] for r in rows)/len(rows),
                delta=sum(r["delta"] for r in rows)/len(rows),
                interval=np.quantile(totals/sizes, [.025, .975]).tolist())


def describe(sample):
    first = {}
    for row in sample:
        first.setdefault(row["entry"][:10], row)
    return dict(all=paired_summary(sample), first=paired_summary(list(first.values())),
                continuous=paired_summary([r for r in sample if not r["gap"]]))


def regular_days(fills):
    """Keep triggered retries with the stop that enabled them. Early fills are separate."""
    days = defaultdict(list)
    first_risk = {}
    multiples = []
    for tr in fills:
        if tr["ounces"] != 20:
            continue
        risk = (tr["side"]*(tr["price"]-tr["stop"])+30)*20
        multiples.append(tr["pnl"]/risk)
        if tr["entry"][11:16] >= "06:00":
            days[tr["entry"][:10]].append(tr["pnl"])
            first_risk.setdefault(tr["entry"][:10], risk)
    retries = [v for v in days.values() if len(v) >= 2]
    # Arithmetic attribution only. No hypothetical change to stops, exits or later trades.
    daily = [(sum(v), first_risk[d]) for d, v in days.items()]
    return dict(count=len(multiples), mean_r=sum(multiples)/len(multiples),
                days=len(daily), over=sum(p > risk for p, risk in daily),
                capped=sum(min(p, risk) for p, risk in daily),
                excess=sum(max(0, p-risk) for p, risk in daily),
                retry_days=len(retries), first=sum(v[0] for v in retries),
                second=sum(v[1] for v in retries), third=sum(sum(v[2:]) for v in retries),
                positive=sum(sum(v) > 0 for v in retries),
                single=sum(v[0] for v in days.values() if len(v) == 1))


def earnings(ledger, fills):
    """Keep account outcomes separate from hypothetical cash payouts."""
    closed = [a for a in ledger[0] if a[2] != "pending"]
    winners = [a for a in closed if a[2] == "target_reached"]
    positive = [a[3] for a in closed if a[2] == "failed_timeout" and a[3] > 0]
    periods = {}
    for key, lo, hi in (("all", "2020", "2027"), ("first", "2020", "2025"), ("last", "2025", "2027")):
        subset = [t for t in fills if lo <= t["entry"] < hi]
        series = [t["pnl"] for t in subset]
        periods[key] = dict(count=len(series), net=sum(series), wins=sum(p > 0 for p in series),
                            positive=sum(p for p in series if p > 0), losses=sum(p < 0 for p in series),
                            regular=regular_days(subset))
    return dict(ended=len(closed), passed=len(winners), winning_net=sum(a[3] for a in winners),
                positive_timeout=len(positive), timeout_net=sum(positive),
                under_1000=sum(p < 100000 for p in positive), median_timeout=median(positive),
                losing_net=sum(a[3] for a in closed if a[3] < 0), periods=periods)


def study():
    signals = defaultdict(dict)
    for r in read("swing_sides")["rows"]:
        if r["bar"] >= "2020":
            signals[r["bar"][:10]][r["bar"]] = r
    units = {r["bar"][:10]: r["unit"] for r in read("swing_streak")["rows"]}
    plans, index = read(SOURCE.stem), quote_index()
    rows, totals, days, sample = [], Counter(), {}, []
    by_day = defaultdict(list)
    for date, ref in plans.items():
        day = get_day(date, index)
        base = prepare(day, ref)
        batch = observe(day, base, signals[date], units[date], sample)
        if not batch:
            print("Path mismatch", date)
            return None
        legs, counts = batch
        totals.update(counts)
        rows.extend(legs)
        pos = {s: i for i, s in enumerate(day.q.stamps)}
        free = []
        for r in legs:
            if r["outcome"] != "same" or r["pnl"] <= 0:
                continue
            by_day[date].append(r)
            if r["group"] == "free":
                k, j = pos[r["entry"]], pos[r["exit"]]
                tr = cut(order(day, k, r["side"]), j)
                free.append(dict(r, start=k, finish=j, mark=int(tr[7].max(initial=0))))
        days[date] = ceiling(day, base, free)
    ledger = read("reverse_signals_books")["base-0-0"]
    accounts = []
    for acct in ledger[0]:
        if acct[2] != "failed_timeout":
            continue
        dates = dates_for(acct[0], plans)
        if sum(ledger[-1][d] for d in dates) != acct[3]:
            return None
        legs = [r for d in dates for r in by_day[d]]
        free = [r for r in legs if r["group"] == "free"]
        cap = suffix([days[d] for d in dates])[0]
        accounts.append(dict(start=acct[0], net=acct[3], alone=capacity(legs),
                             plus=capacity(free, acct[3]), bound=cap))
    result = dict(signals=sum(map(len, signals.values())), counts=totals, rows=rows,
                  accounts=accounts, days=days, median=median(a["net"] for a in accounts))
    result["sample"] = sample
    result["summary"] = describe(sample)
    result["earnings"] = earnings(ledger, read("reverse_signals_trades")["base"])
    result["early"] = regular_days(read("reverse_signals_early_trades")["base"])
    result["checks"] = possible_starts(result)
    return result if result["checks"] is not None else None


if __name__ == "__main__":
    result = study()
    if result:
        print(result["signals"], len(result["rows"]), result["counts"])
        print(save("recovery_space", result))
