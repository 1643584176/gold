"""First regular stop: decide at the close of minute 30, execute at open 31."""
import json

import numpy as np

from .m1_account_risk import Risk, cents
from .m1_accounts import DAILY, PathBook, defensive, limited, local, reset_if_due
from .m1_box_reentry import tails
from .m1_execution import net, order, valid
from .m1_idle_swing import run, sessions
from .m1_market import ROOT, parse_start, prefix, save
from .m1_post_stop import earlier, stopped
from .m1_window_ceiling import opportunity, rolling


MODES = ("base", "recover", "always", "skip")


def signal(day, j, side, stop):
    """None denotes a missing window. False denotes a valid window without recovery."""
    k = j+31
    if k >= day.cutoff or day.times[k]-day.times[j] != 31:
        return None
    q = day.q
    price = int(q.close[k-1])
    midpoint2 = int(q.high[j+1:k].max())+int(q.low[j+1:k].min())
    mark = price+(int(q.spread[k-1]) if side < 0 else 0)
    return side*(2*price-midpoint2) > 0 and side*(mark-stop) >= 0


def alternatives(day, base, info, choices):
    off = int(day.times[base[0][0]] < 360)
    first = base[off]
    plans = dict.fromkeys(choices, base)
    if not stopped(day, first):
        return plans
    head = base[:off+1]
    plans["skip"] = head
    _, side, _, stop, j = first[:5]
    k = j+31
    ready = signal(day, j, side, stop)
    info.update(side=side, stopped_at=day.q.stamps[j], recovered=ready)
    if ready is None:
        return plans
    if signal(prefix(day, k), j, side, stop) != ready:
        return None
    entry = order(day, k, side)
    if not valid(entry):
        info["invalid"] = True
        return plans
    seq = tails(day, first, entry)
    if not seq or (len(seq) > 1 and seq[1][0] <= seq[0][4]):
        return None
    info["entry"] = day.q.stamps[k]
    plans["always"] = head+seq
    if ready:
        plans["recover"] = plans["always"]
    return plans


class PragueRisk(Risk):
    """Independent visible-quote audit for the default book, including micro orders."""
    def add(self, day, r, i, j, *, day_open=None, ounces=20, entry_fee=200):
        audit, q = self.audit, day.q
        side = 1 if r["side"] == "long" else -1
        ask = q.spread[i-1:j] if side < 0 else 0
        prices = (q.low if side > 0 else q.high)[i:j+1]+ask
        low = self.balance-entry_fee+side*(prices-cents(r["entry"]))*ounces
        final = int(q.op[j])+(int(q.spread[j-1]) if side < 0 else 0)
        low[-1] = min(cents(r["balance"]), self.balance-entry_fee+side*(final-cents(r["entry"]))*ounces)
        start, end = local(q.stamps[i]), local(q.stamps[j])
        if start != self.date:
            self.date, self.opening = start, self.balance
        if start != end:
            split = next(p for p in range(i+1, j+1) if local(q.stamps[p]) != start)
            audit.worst = max(audit.worst, self.opening-int(low[:split-i].min()))
            audit.crossings.append((q.stamps[split-1], q.stamps[split]))
            self.date, self.opening = end, self.balance
            low = low[split-i:]
        audit.worst = max(audit.worst, self.opening-int(low.min()))
        audit.gaps += int(np.count_nonzero(np.diff(day.times[i:j+1]) != 1))
        if ounces == 20 and q.stamps[i] == audit.expected:
            audit.executed.append(q.stamps[i])
            audit.fills[day.date] = dict(entry=q.stamps[i], exit=q.stamps[j], side=side,
                                         pnl=cents(r["balance"])-self.balance)
        super().add(day, r, i, j, day_open=day_open, ounces=ounces, entry_fee=entry_fee)


class Audit:
    def __init__(self, start):
        self.book = PathBook(parse_start(start))
        self.worst = self.gaps = 0
        self.executed, self.crossings = [], []
        self.fills = {}

    def step(self, day, base, plan, expected):
        book, now = self.book, parse_start(day.date)
        self.expected = expected
        if book.start.date() > now.date():
            return True
        reset_if_due(book, now)
        if not isinstance(book.risk, PragueRisk):
            book.risk = PragueRisk()
            book.risk.audit = self
            book.risk.date = None
        seq = limited(day, base) if defensive(book, now) else base if book.finishing else plan
        return book.step(day, now, seq, {})


def replay(records, name, start, *, modes=MODES, variants=alternatives):
    audits = {mode: Audit(start) for mode in modes}
    events = {}
    last = None

    def planner(day, base, info, choices):
        nonlocal last
        last = day.last
        plans = variants(day, base, info, choices)
        if not plans:
            return None
        if info:
            info["pnl"] = {m: sum(map(net, plans[m])) for m in choices}
            info["count"] = {m: len(plans[m]) for m in choices}
            events[day.date] = info
        for mode, audit in audits.items():
            if not audit.step(day, base, plans[mode], info.get("entry")):
                return None
        return plans

    path = run(records, choices=modes, planner=planner, name=name, start=start, cross=True)
    if not path:
        return
    books = json.loads(path.read_text(encoding="utf-8"))
    checks = {}
    for mode, audit in audits.items():
        audit.book.finish(parse_start(last), "pending")
        normal = books[mode+"-0-0"]
        if [list(a) for a in audit.book.accounts] != normal[0] or audit.worst > DAILY:
            print("Account audit failed", mode)
            return
        checks[mode] = dict(daily=audit.worst, gaps=audit.gaps, crossings=audit.crossings,
                            executed=audit.executed, fills=audit.fills)
    print(save(name, dict(events=events, checks=checks, accounts=path.name)), flush=True)
    return True


def paired(base, candidate):
    dates = base.keys() | candidate.keys()
    diff = [candidate.get(d, 0)-base.get(d, 0) for d in dates]
    return dict(delta=sum(diff), ex_top5=sum(sorted(diff)[:-5]),
                loss_days=sum(v < 0 for v in candidate.values()))


def report(name, modes=MODES):
    """Separate all-event paper comparisons from actual account daily changes."""
    data = json.loads((ROOT/(name+".json")).read_text(encoding="utf-8"))
    books = json.loads((ROOT/data["accounts"]).read_text(encoding="utf-8"))
    paper = {m: {d: row["pnl"][m] for d, row in data["events"].items()} for m in modes}
    result = {}
    for mode in modes:
        actual = books[mode+"-0-0"]
        ended = [a for a in actual[0] if a[2] != "pending"]
        result[mode] = dict(ended=len(ended), losses=sum(a[3] < 0 for a in ended),
                            net=sum(actual[-1].values()), daily=data["checks"][mode]["daily"],
                            drawdown=max(a[4] for a in actual[0]), minimum=min(a[6] for a in actual[0]),
                            paper=paired(paper["base"], paper[mode]),
                            actual=paired(books["base-0-0"][-1], actual[-1]),
                            passes={c: [sum(a[2] == "target_reached" for a in books[f"{mode}-{n}-{c}"][0])
                                        for n in range(14)] for c in (0, 20, 40)})
    return result


def main():
    if not replay(earlier(), "recover31_early", "2017-01-01"):
        return
    if not replay(sessions(), "recover31", "2020-01-01"):
        return
    print(save("recover31_summary", {n: report(n) for n in ("recover31_early", "recover31")}))
    windows = rolling(modes=MODES, planner=alternatives)
    if windows:
        print(save("recover31_windows", windows))
        for mode, rows in windows.items():
            print(mode, opportunity(rows)[:3])


if __name__ == "__main__":
    main()
