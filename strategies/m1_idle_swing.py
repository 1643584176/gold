"""Reprice frozen baseline signals. Use a separate account per mode and starting date."""
import json
from datetime import timedelta

from .m1_accounts import PathBook, defensive, limited, reset_if_due
from .m1_baseline import STEM, generate
from .m1_execution import costlier, rebuild, restore
from .m1_market import ROOT, get_day, parse_start, quote_index, save


SOURCE = ROOT/(STEM+".json")


def sessions(source=SOURCE):
    if source == SOURCE and not source.exists():
        generated = generate()
        if not generated:
            return
        save(STEM, generated)
    idx = quote_index()
    for stamp, row in json.loads(source.read_text(encoding="utf-8")).items():
        yield get_day(stamp, idx), row


def prepare(day, row):
    return restore(day, row["both"]) if "both" in row else rebuild(day, row["base"])


def run(records=None, *, choices=("base",), offsets=range(14), costs=(0, 20, 40),
        name="baseline", source=SOURCE, cross=False, planner=None, start="2020-01-01"):
    """Only use complete sessions. The planner receives the original, target-free fills."""
    begin = parse_start(start)
    books = {(m, n, c): PathBook(begin+timedelta(days=n))
             for m in choices for n in offsets for c in costs if cross or not n or not c}
    for (_, _, c), b in books.items():
        b.fee += c//2
    last = None
    for day, row in sessions(source) if records is None else records:
        base = prepare(day, row)
        if not base:
            return None
        plans = planner(day, base, {}, choices) if planner else {"base": base}
        if not plans or not set(choices).issubset(plans):
            return None
        guarded = limited(day, base)
        now, fills, cache = parse_start(day.date), {}, {}
        last = day.last
        for (m, n, c), book in books.items():
            if book.start.date() > now.date():
                continue
            reset_if_due(book, now)
            # A cost-dependent signal may select a different exit before repricing fills.
            seq = guarded if defensive(book, now) else base if book.finishing else plans.get((m, c), plans[m])
            key = tuple(id(t) for t in seq), c
            if key not in fills:
                fills[key] = tuple(costlier(t, c) for t in seq) if c else seq
            if not book.step(day, now, fills[key], cache.setdefault(key, {})):
                print("Execution mismatch", day.date, m, n, c)
                return None
    if last is None:
        return None
    out = {}
    for (m, n, c), book in books.items():
        book.finish(parse_start(last), "pending")
        if sum(book.daily.values()) != sum(a[3] for a in book.accounts):
            return None
        out[f"{m}-{n}-{c}"] = [*book.record(), book.peaks, book.daily]
    return save(name+"_"+source.stem, out)


if __name__ == "__main__":
    print(run())
