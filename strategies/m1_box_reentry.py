"""Paired re-entry diagnostics after the first regular stop. All amounts are cents."""
from collections import defaultdict

from .m1_baseline import opportunities
from .m1_execution import net, order, stop_distance, valid
from .m1_idle_swing import prepare, sessions
from .m1_market import prefix, save
from .m1_post_stop import earlier, fixed_entry, stopped
from .m1_setup import box, extend, retest, warnings


def regular(day, slot):
    if slot is None:
        return None
    trade = order(day, *slot)
    return trade if valid(trade) else None


def tails(day, first, second):
    if second is None:
        return ()
    seq = extend(day, (first, second), "third")
    return seq[1:] if seq else None


def filtered(day, first, raw, event):
    """A delayed first entry keeping the initial stop also keeps the initial sprint flag."""
    if not event:
        return None
    k, side, _, stop, j = first[:5]
    if raw[0] != day.q.stamps[k]:
        old = day.q.stamps.index(raw[0])
        price = int(day.q.close[old-1])
        old_stop = price-side*stop_distance(price)+(int(day.q.spread[old-1]) if side < 0 else 0)
        if old_stop == stop and raw[1] == day.q.stamps[j]:
            k = old
    if (warnings(prefix(day, k), k, side) or {}).get("sprint"):
        return retest(day, j, event, side)
    return event[0], side


def compare(day, ref, main):
    first = main[0]
    side, j = first[1], first[4]
    event = box(day, j, 30)
    if event and box(prefix(day, event[0]), j, 30) != event:
        return None
    raw = ref["base"][int(ref["base"][0][0][11:16] < "06:00")]
    slot = filtered(day, first, raw, event)
    always = retest(day, j, event, side) if event else None
    if always and retest(prefix(day, always[0]), j, event, side) != always:
        return None
    if slot and filtered(prefix(day, slot[0]), first, raw, event) != slot:
        return None
    original = main[1] if len(main) > 1 else None
    before = regular(day, slot)
    if bool(before) != bool(original):
        print("Retest mismatch", day.date, slot, original and original[:2])
        return None
    if original and original[:2] != before[:2]:
        race = opportunities(day, *before[:2]).get("race")
        if (not race or race[0] != original[0] or original[1] != side or
                opportunities(prefix(day, race[0]), *before[:2]).get("race") != race):
            print("Delay mismatch", day.date, before[:2], original[:2], race)
            return None
    plans = dict(skip=None, fixed=fixed_entry(day, j, side, 32),
                 same=regular(day, (event[0], side) if event else None),
                 follow=regular(day, event), retest=before, always=regular(day, always),
                 delayed=regular(day, original[:2] if original else None),
                 frozen=original)
    group = "none" if not event else "aligned" if event[1] == side else "opposed"
    row = dict(date=day.date, side=side, group=group, stop_time=day.q.stamps[j],
               breakout=day.q.stamps[event[0]] if event else None, plans={})
    for name, trade in plans.items():
        seq = tails(day, first, trade)
        if seq is None:
            return None
        if name == "frozen" and [t[:6] for t in seq] != [t[:6] for t in main[1:]]:
            print("Third mismatch", day.date)
            return None
        row["plans"][name] = [dict(entry=day.q.stamps[t[0]], exit=day.q.stamps[t[4]],
                                   side=t[1], stop=t[3], net=net(t)) for t in seq]
    return row


def paired(rows, name, reference, legs):
    amounts, delta = [], []
    trades = extra = skipped = skip_delta = changed = 0
    for row in rows:
        a = row["plans"][name][:legs]
        b = row["plans"][reference][:legs]
        pnl = sum(t["net"] for t in a)
        amounts.append(pnl)
        delta.append(pnl-sum(t["net"] for t in b))
        if b and not a:
            skipped += 1
            skip_delta += delta[-1]
        if a and b and a[0]["entry"] != b[0]["entry"]:
            changed += 1
        trades += len(a)
        extra += len(a)-len(b)
    return dict(days=len(rows), trades=trades, net=sum(amounts), ex_top5=sum(sorted(amounts)[:-5]),
                extra4=sum(amounts)-400*trades, extra8=sum(amounts)-800*trades,
                delta=sum(delta), delta_ex_top5=sum(sorted(delta)[:-5]),
                delta4=sum(delta)-400*extra, delta8=sum(delta)-800*extra,
                skipped=skipped, skip_delta=skip_delta, shifted=changed)


def summarize(rows):
    groups = defaultdict(list)
    for row in rows:
        for period in ("all", row["date"][:4]):
            direction = "long" if row["side"] == 1 else "short"
            for shape in ("all", row["group"], row["group"]+"_"+direction):
                groups[period+"/"+shape].append(row)
    result = {}
    for key, group in sorted(groups.items()):
        for legs in (1, 2):
            # The earlier fixed-time decision cannot condition on a later breakout.
            table = {name: paired(group, name, "frozen", legs) for name in group[0]["plans"]
                     if name != "fixed" or key.endswith("/all")}
            if key.endswith("/all"):
                table["same-fixed"] = paired(group, "same", "fixed", legs)
            for a, b in (("same", "follow"), ("retest", "same"), ("always", "retest"),
                         ("delayed", "retest"), ("frozen", "delayed")):
                table[a+"-"+b] = paired(group, a, b, legs)
            result[f"{key}/{legs}"] = table
    return result


def run(records, name):
    rows = []
    for day, ref in records:
        base = prepare(day, ref)
        if not base:
            print("Invalid reference", day.date)
            return
        main = base[int(day.times[base[0][0]] < 360):]
        if not stopped(day, main[0]):
            continue
        row = compare(day, ref, main)
        if not row:
            print("Re-entry mismatch", day.date)
            return
        rows.append(row)
    if rows:
        print(len(rows), save(name, dict(rows=rows, stats=summarize(rows))), flush=True)


if __name__ == "__main__":
    run(earlier(), "box_reentry_early")
    run(sessions(), "box_reentry")
