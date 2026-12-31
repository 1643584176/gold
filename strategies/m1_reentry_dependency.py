"""Remove one first-conflict action at a time and replay each default serial account."""
import json

from .m1_accounts import defensive, limited, reset_if_due
from .m1_bollinger_replay import CachedBook
from .m1_departure_reentry import NAME, SOURCE, evidence, schedule
from .m1_fixed_clock import read, write
from .m1_idle_swing import prepare
from .m1_lot_size import summary
from .m1_market import parse_start
from .m1_recent import PERIOD
from .m1_recent_quotes import sessions


def run():
    source = read(SOURCE+"events")
    base_plans = read("base_recent_plans")
    audit, ledgers = read(NAME+"audit"), read(NAME+"books")
    begin = parse_start(PERIOD[2])
    events, trades = read(NAME+"events"), read(NAME+"trades")
    variants = {}
    for m, v in audit.items():
        reopens = {x.get("requested") for x in v["actions"].values()}
        extra = [t["entry"] for t in trades[m] if t["ounces"] == 20 and t["entry"] not in reopens
                 and t["entry"] in events[t["entry"][:10]]["plans"][m]["added"]]
        variants[m] = {stamp: CachedBook(begin, 20) for stamp in (None, *v["actions"], *extra)}
    last = None
    for d, day in sessions().items():
        base = prepare(day, base_plans[d])
        observed = evidence(day, base, source[d]["events"])
        if observed is None:
            return None
        now, last = parse_start(d), parse_start(day.last)
        guard = limited(day, base)
        guard_cache = {}
        for m, cases in variants.items():
            regular = schedule(day, base, *observed, m)
            if regular is None:
                return None
            normal_cache = {}
            for stamp, book in cases.items():
                reset_if_due(book, now)
                if defensive(book, now) or book.finishing:
                    path, cache = guard, guard_cache
                elif stamp and stamp[:10] == d:
                    if stamp in audit[m]["actions"]:
                        replacement = schedule(day, base, *observed, m, omit=stamp)
                        key = "actions"
                    else:
                        orders, trials = observed
                        filtered = {k: side for k, side in orders.items() if day.q.stamps[k] != stamp}
                        replacement = schedule(day, base, filtered, trials, m)
                        key = "added"
                    if not replacement or stamp not in regular[1][key] or stamp in replacement[1][key]:
                        return None
                    path, cache = replacement[0], {}
                else:
                    path, cache = regular[0], normal_cache
                if not book.step(day, now, path, cache):
                    return None
    records, extras = {}, {}
    for m, cases in variants.items():
        records[m], extras[m] = {}, {}
        for stamp, book in cases.items():
            book.finish(last, "pending")
            if stamp is None:
                record = [*book.record(), book.peaks, book.daily]
                if json.loads(json.dumps(record, default=int)) != ledgers[m+"-0-0"]:
                    return None
                continue
            if sum(book.daily.values()) != sum(a[3] for a in book.accounts):
                return None
            target = records if stamp in audit[m]["actions"] else extras
            target[m][stamp] = dict(summary(book), passed_starts=[
                a[0] for a in book.accounts if a[2] == "target_reached"])
    write(NAME+"extra_omissions", extras)
    return write(NAME+"omissions", records)


if __name__ == "__main__":
    print(run())
