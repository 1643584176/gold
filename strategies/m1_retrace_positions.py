"""Locate large-leg checkpoints in the unchanged default FTMO simulation."""
import json
from collections import Counter, defaultdict

import numpy as np

from .m1_account_risk import cents
from .m1_accounts import reset_if_due
from .m1_idle_swing import prepare, sessions
from .m1_market import ROOT, parse_start, save
from .m1_recover31 import Audit, PragueRisk
from .m1_retrace_profile import summarize as profile_report


class FillRisk(PragueRisk):
    def add(self, day, r, i, j, *, day_open=None, ounces=20, entry_fee=200):
        self.audit.ledger.append(dict(entry=day.q.stamps[i], exit=day.q.stamps[j],
                                      side=1 if r["side"] == "long" else -1, ounces=ounces,
                                      pnl=cents(r["balance"])-self.balance))
        super().add(day, r, i, j, day_open=day_open, ounces=ounces, entry_fee=entry_fee)


def position(fills, stamp, side):
    """At the bar close, stop or open-price exits on this bar are already flat."""
    for f in fills:
        if f["entry"] <= stamp < f["exit"]:
            state = "aligned" if f["side"] == side else "opposed"
            return ("micro" if f["ounces"] == 1 else state), f["entry"]
    return "flat", None


def checkpoints(day, fills, event):
    q = day.q
    k, b = q.stamps.index(event["launch"])+1, q.stamps.index(event["bar"])
    side = event["side"]
    if k >= b or day.times[b]-day.times[k-1] != b-k+1:
        return None
    hit = np.flatnonzero(side*(q.close[k:b]-q.op[k]) >= 4*event["unit"])
    if not len(hit):
        return None
    times = dict(launch=event["launch"], large=q.stamps[k+hit[0]], reversal=event["bar"])
    states = {name: position(fills, stamp, side) for name, stamp in times.items()}
    return dict(times=times, states=states, side=side, end=event["end"], first=event["first"])


def summarize(events):
    return {stage: Counter(e["states"][stage][0] for e in events)
            for stage in ("launch", "large", "reversal")}


def aligned_profiles(events, source):
    by_bar = {r["bar"]: r for r in source}
    first, all_aligned = {}, []
    for event in events:
        state, entry = event["states"]["reversal"]
        if state == "aligned":
            row = by_bar[event["times"]["reversal"]]
            all_aligned.append(row)
            first.setdefault(entry, row)
    return dict(all=profile_report(all_aligned), first_per_trade=profile_report(list(first.values())))


def main():
    source = json.loads((ROOT/"retrace_profile.json").read_text(encoding="utf-8"))["rows"]
    reference = json.loads((ROOT/"spread_recovery.json").read_text(encoding="utf-8"))
    expected = json.loads((ROOT/reference["accounts"]).read_text(encoding="utf-8"))["base-0-0"]
    pending = defaultdict(list)
    for key, group in source.items():
        for event in group:
            if event["bar"] >= "2020":
                pending[event["bar"][:10]].append((key, event))
    audit = Audit("2020-01-01")
    audit.ledger = []
    book = audit.book
    rows = {k: [] for k in source}
    for day, row in sessions():
        last = day.last
        base = prepare(day, row)
        before = len(audit.ledger)
        reset_if_due(book, parse_start(day.date))
        if not isinstance(book.risk, FillRisk):
            book.risk = FillRisk()
            book.risk.audit = audit
            book.risk.date = None
        if not base or not audit.step(day, base, base, None):
            print("Baseline replay failed", day.date)
            return
        fills = audit.ledger[before:]
        if sum(f["pnl"] for f in fills) != book.daily.get(day.date, 0):
            print("Fill total mismatch", day.date)
            return
        for key, event in pending.pop(day.date, []):
            item = checkpoints(day, fills, event)
            if item is None:
                print("Checkpoint mismatch", day.date)
                return
            rows[key].append(item)
    book.finish(parse_start(last), "pending")
    actual = [*book.record(), book.peaks, book.daily]
    if pending or json.loads(json.dumps(actual, default=int)) != expected:
        print("Coverage or account mismatch")
        return
    report = {k: summarize(v) for k, v in rows.items()}
    aligned = {k: aligned_profiles(v, source[k]) for k, v in rows.items()}
    print(save("retrace_positions", dict(rows=rows, report=report, aligned=aligned, fills=audit.ledger,
                                         gaps=audit.gaps, crossings=audit.crossings, worst=audit.worst)))
    print(report)


if __name__ == "__main__":
    main()
