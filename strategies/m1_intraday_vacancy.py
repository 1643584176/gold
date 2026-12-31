"""Independent intraday entries without forcing the regular position to exit."""
from collections import Counter

from .m1_accounts import limited
from .m1_execution import anchored, cut, net
from .m1_fixed_clock import read, write
from .m1_intraday_wave import SOURCE, Study, evaluate, trailing
from .m1_market import prefix
from .m1_recent import PERIOD


LABEL = "intraday_vacancy"
MODES = ("base", "window", "priority", "all_day")


def window(day, base, entries):
    """The first 30 and later 15 completed bars are reserved for forming the next box."""
    result, added = [], []
    number = 0
    for tr in base:
        if result and result[-1][4] >= tr[0]:
            return None
        result.append(tr)
        if day.times[tr[0]] < 360:
            continue
        number += 1
        end = tr[4]
        deadline = min(day.cutoff, end+1+(30 if number == 1 else 15))
        for k in entries:
            if k <= result[-1][4] or k >= deadline:
                continue
            t = trailing(day, k, 1)
            if t is not None:
                result.append(cut(t, deadline) if t[4] >= deadline else t)
                added.append(day.q.stamps[k])
    return tuple(result), dict(added=added)


def delayed(day, tr):
    """The regular signal arrived while occupied. After one bar, retain only a live stop."""
    k, side, _, stop = tr[:4]
    deadline = day.cutoff
    if day.times[k] < 360:
        deadline = min(deadline, int(day.times.searchsorted(345)))
    if k+1 >= deadline or day.times[k+1]-day.times[k] != 1:
        return None
    view = prefix(day, k+1)
    low = int(view.q.low[k]) if side > 0 else int(view.q.high[k]+view.q.spread[k-1])
    if side*(low-stop) <= 0:
        return None
    new = anchored(day, k+1, side, stop)
    if new is not None and new[4] >= deadline:
        return cut(new, deadline)
    return new


def priority(day, base, entries, all_day, *, extra_order=trailing):
    first = limited(day, base)[0][0]
    queue = [(t[0], 0, t) for t in base]
    queue.extend((k, 1, None) for k in entries if all_day or k > first)
    result, added, postponed, lost = [], [], [], []
    occupied = cancelled = False
    for k, extra, t in sorted(queue, key=lambda v: v[:2]):
        if extra:
            if result and result[-1][4] >= k:
                continue
            new = extra_order(day, k, 1)
            if new is not None:
                result.append(new)
                occupied = True
                added.append(day.q.stamps[k])
            continue
        if cancelled:
            continue
        if occupied and result[-1][4] >= k:
            # At k-1 the new instruction is known. Exit the extra at k's open.
            # A delayed replacement can only start at k+1, never at that same open.
            result[-1] = cut(result[-1], k)
            original = t
            t = delayed(day, original[:4])
            if t is None:
                lost.append(day.q.stamps[k])
                cancelled = k >= first
            else:
                # A changed stop time would invalidate all subsequent frozen retries.
                # Invalidate the entire study in that case, never select individual trades.
                if t[4:6] != original[4:6]:
                    return None
                postponed.append(day.q.stamps[k])
        occupied = False
        if t is not None:
            result.append(t)
    return tuple(result), dict(added=added, postponed=postponed, lost=lost)


class Vacancy(Study):
    def __init__(self, signals):
        super().__init__(signals, modes=MODES)
        self.days = {}

    def __call__(self, day, base, distance):
        signal = self.signals[day.date]
        if signal["previous"] >= day.date:
            return None
        entries = [k for k, label, s in signal["events"] if label == "expand" and s == 1]
        if any(k >= day.cutoff or day.times[k]-day.times[k-1] != 1 for k in entries):
            return None
        paths, info = dict(base=base), {}
        for m in self.modes[1:]:
            result = (window(day, base, entries) if m == "window"
                      else priority(day, base, entries, m == "all_day"))
            if result is None:
                return None
            seq, info[m] = result
            if any(t[4] >= u[0] for t, u in zip(seq, seq[1:])):
                return None
            paths[m] = seq
            # Separate changes to the normal daily plan from account-dependent truncation.
            extra = set(info[m]["added"])
            info[m]["extra_net"] = sum(net(t) for t in seq if day.q.stamps[t[0]] in extra)
            info[m]["plan_delta"] = sum(map(net, seq))-sum(map(net, base))
            if info[m].get("postponed"):
                starts = set(info[m]["postponed"])
                info[m]["delayed_entries"] = [day.q.stamps[t[0]+1] for t in base
                                              if day.q.stamps[t[0]] in starts]
            for t in (*seq, *limited(day, base)):
                self.expected[m][day.q.stamps[t[0]]] = [t[1], t[2], t[3], day.q.stamps[t[4]]]
        self.days[day.date] = info
        return paths, dict.fromkeys(self.modes, {}), dict.fromkeys(self.modes, limited(day, base)), {}, Counter()


def review(events):
    """Keep actual outcomes and the diagnostic uncapped plans in separate fields."""
    name = LABEL+"_recent_0"
    books, logs, windows = (read(name+"_"+k) for k in ("books", "trades", "windows"))
    ref = books["base-0-0"][-1]
    audit = {}
    for m in MODES[1:]:
        rows = {d: info[m] for d, info in events.items()}
        if rows.keys() != ref.keys() or any(t["exit"] >= u["entry"]
                                          for t, u in zip(logs[m], logs[m][1:])):
            return None
        daily = books[m+"-0-0"][-1]
        actual = {t["entry"]: t for t in logs[m] if t["ounces"] == 20}
        added = [actual[k] for r in rows.values() for k in r["added"] if k in actual]
        delayed_count = sum(k in actual for r in rows.values() for k in r.get("delayed_entries", []))
        plan = [r["plan_delta"] for r in rows.values()]
        change = [daily[d]-ref[d] for d in rows]
        if any(a[0] != b[0] for a, b in zip(windows["base"], windows[m], strict=True)):
            return None
        changed = [[a[0], a[2], a[3], b[2], b[3]]
                   for a, b in zip(windows["base"], windows[m]) if a[2] != b[2]]
        audit[m] = dict(actual_delta=sum(change), actual_without_five=sum(sorted(change)[:-5]),
                        actual_additions=len(added), actual_extra_net=sum(t["pnl"] for t in added),
                        actual_delays=delayed_count, matched_status_changes=changed,
                        plan_delta=sum(plan), plan_without_five=sum(sorted(plan)[:-5]),
                        plan_extra_net=sum(r["extra_net"] for r in rows.values()))
    return write(name+"_audit", audit)


def run():
    data = read(SOURCE)
    if tuple(data["period"]) != PERIOD:
        return None
    study = Vacancy(data["signals"])
    if evaluate(LABEL, study):
        write(LABEL+"_recent_0_events", study.days)
        return review(study.days)
    return None


if __name__ == "__main__":
    print(run())
