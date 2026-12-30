"""Frozen XAUUSD signals in the opposite direction, with independent 20 oz accounts."""
from collections import Counter, deque
from datetime import timedelta

from .m1_accounts import defensive, limited, reset_if_due
from .m1_baseline import opportunities
from .m1_execution import anchored, annotated, costlier, cut, net, order, valid
from .m1_idle_swing import SOURCE, sessions
from .m1_lot_size import SizeBook, summary
from .m1_market import ROOT, parse_start, prefix, save
from .m1_recover31 import paired
from .m1_setup import box, next_signal, retest, warnings
from .m1_window_ceiling import opportunity, rolling


MODES = ("base", "reverse", "rebuild")


def mirror(day, trade):
    """Reflect the stop radius from the last closed bid/ask, including anchored stops."""
    k, d, _, stop = trade[:4]
    level = int(day.q.close[k-1])+(int(day.q.spread[k-1]) if d < 0 else 0)
    tr = order(day, k, -d, distance=d*(level-stop))
    if day.times[k] < 360:
        cap = min(day.cutoff, int(day.times.searchsorted(345)))
        if tr[4] >= cap:
            tr = cut(tr, cap)
    return tr


def opposite(day, base, stats):
    """The paper strategy keeps emitting signals even when the reverse book is busy."""
    seq = []
    for trade in base:
        if seq and trade[0] <= seq[-1][4]:
            stats["occupied"] += 1
            continue
        tr = mirror(day, trade)
        # On identical quotes a double reflection must restore the frozen execution.
        if mirror(day, tr)[:6] != trade[:6]:
            print("Unexpected exit", day.date, trade[:6])
            return None
        if not valid(tr):
            stats["invalid"] += 1
            continue
        seq.append(tr)
    return tuple(seq)


def third_leg(day, second):
    if second[4] >= day.cutoff:
        return (second,)
    slot = next_signal(day, second[4], 15, "toward")
    if not slot:
        return (second,)
    k, d = slot
    if next_signal(prefix(day, k), second[4], 15, "toward") != slot:
        return None
    third = order(day, k, -d)
    return (second, third) if valid(third) else (second,)


def retries(day, first, history, stats):
    """Use the reverse stop clock. The second follows the actual first side."""
    k, side, _, _, j = first[:5]
    event = box(day, j, 30) if j < day.cutoff else None
    if not event:
        return ()
    if box(prefix(day, event[0]), j, 30) != event:
        return None
    i = event[0]
    if (warnings(prefix(day, k), k, side) or {}).get("sprint"):
        slot = retest(day, j, event, side)
        if not slot:
            return ()
        i = slot[0]
        if retest(prefix(day, i), j, event, side) != slot:
            return None
    second = order(day, i, side)
    if not valid(second):
        return ()
    plain = third_leg(day, second)
    if plain is None or day.times[i] >= 900:
        return plain
    # Re-estimate the frozen second-entry timing gate on prior reversed paper trades.
    timing = opportunities(day, i, side).get("race")
    if not timing:
        return plain
    at = timing[0]
    if opportunities(prefix(day, at), i, side).get("race") != timing:
        return None
    late = anchored(day, at, side, second[3]) if at <= second[4] else None
    if late is None:
        late = order(day, at, side)
    if not valid(late):
        return plain
    delayed = third_leg(day, late)
    if delayed is None:
        return None
    use = day.date >= "2023-01-01" and len(history) == 20 and sum(history) > max(0, max(history))
    history.append(sum(map(net, delayed))-sum(map(net, plain)))
    stats["delayed"] += int(use)
    return delayed if use else plain


def compare(source, start, name):
    begin = parse_start(start)
    books = {(m, n, c): SizeBook(begin+timedelta(days=n), 20, c, log=n == c == 0)
             for m in MODES for n in range(14) for c in (0, 20, 40)}
    history, stats, signals = deque(maxlen=20), Counter(), {}
    last = None

    def plans(day, base, info, modes):
        nonlocal last
        last = day.last
        now = parse_start(day.date)
        reverse = opposite(day, base, stats)
        off = int(day.times[base[0][0]] < 360)
        if not reverse or len(reverse) <= off or reverse[off][0] != base[off][0]:
            print("Missing initial trade", day.date)
            return None
        extra = retries(day, reverse[off], history, stats)
        if extra is None:
            print("Re-entry mismatch", day.date)
            return None
        rows = dict(base=base, reverse=reverse, rebuild=reverse[:off+1]+extra)
        signals[day.date] = {m: annotated(day, tr) for m, tr in rows.items()}
        priced, guards = {}, {}
        for (m, n, c), book in books.items():
            if now.date() < book.start.date():
                continue
            reset_if_due(book, now)
            if (m, c) not in priced:
                priced[m, c] = tuple(costlier(t, c) for t in rows[m]) if c else rows[m]
                guards[m, c] = limited(day, priced[m, c])
            guard = defensive(book, now)
            if guard and not n and not c:
                stats[m+"_defense"] += 1
            seq = guards[m, c] if guard else priced[m, c]
            if not book.step(day, now, seq, {}):
                print("Ledger mismatch", day.date, m, n, c)
                return None
        return rows

    windows = rolling(sessions(source), modes=MODES, planner=plans, own_signals=True,
                      book_factory=lambda now, mode: SizeBook(now, 20))
    if not windows or not last:
        return None
    results, summaries, logs = {}, {}, {}
    for (mode, n, c), book in books.items():
        book.finish(parse_start(last), "pending")
        if sum(book.daily.values()) != sum(a[3] for a in book.accounts):
            return None
        key = f"{mode}-{n}-{c}"
        results[key] = [*book.record(), book.peaks, book.daily]
        summaries[key] = summary(book)
        if book.log is not None:
            logs[mode] = book.log
            print(name, mode, summaries[key], opportunity(windows[mode])[:3], flush=True)
    delta = {m: paired(books["base", 0, 0].daily, books[m, 0, 0].daily) for m in MODES[1:]}
    save(name+"_plans", signals)
    save(name+"_books", results)
    save(name+"_windows", windows)
    save(name+"_trades", logs)
    return save(name, dict(results=summaries, delta=delta, stats=stats))


def main():
    for src, start, name in ((SOURCE, "2020-01-01", "reverse_signals"),
                             (ROOT/"swing_competing_early_plans.json", "2017-01-01", "reverse_signals_early")):
        if not src.exists() and name == "reverse_signals_early":
            from .m1_post_stop import earlier
            early = {day.date: plan for day, plan in earlier()}
            if not early:
                return
            save(src.stem, early)
        if not compare(src, start, name):
            print("Replay failed", name)
            return


if __name__ == "__main__":
    main()
