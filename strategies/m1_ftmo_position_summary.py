"""Measure follow-through separately from the causal M1 decision and account replay."""

import csv
from collections import Counter
from datetime import datetime, timedelta

from .m1_ftmo_position import HORIZON, OUTCOMES, write_table
from .m1_ftmo_sequence import midnight_utc
from .m1_reclaim import ROOT


def disjoint_events(signals, outcomes):
    eligible = ""
    for s in signals:
        stamp = s["signal_utc"]
        if stamp < eligible or s["location"] == "missing":
            continue
        eligible = (datetime.fromisoformat(stamp) + timedelta(minutes=HORIZON)).isoformat()
        if stamp in outcomes:
            yield {**s, **outcomes[stamp]}


def categories(x):
    yield "all"
    yield x["location"]
    if x["location"] in ("break_high", "break_low"):
        yield "breakout"
        yield "active" if x["active"] == "1" else "ordinary"
        yield "compressed" if x["compressed"] == "1" else "not_compressed"
        yield "accelerating" if x["impulse"] == x["side"] else "not_accelerating"
        yield "energy" if x["energy"] == "1" else "other_breakout"
    if int(x["samples"]):
        yield "favored" if x["odds"] == "1" else "not_favored"


def summarize(events):
    for period, first in (("all", ""), ("since_apr26", midnight_utc("2026-04-01")),
                          ("recent", midnight_utc("2026-10-24"))):
        counts = {}
        for e in events:
            if e["signal_utc"] < first:
                continue
            for key in categories(e):
                c = counts.setdefault(key, Counter())
                c[e["outcome"]] += 1
                c["n"] += 1
                if e["outcome"] in ("up", "down"):
                    aligned = (e["outcome"] == "up") == (e["side"] == "1")
                    c["aligned" if aligned else "opposed"] += 1
        for key, c in counts.items():
            yield (period, key, c["n"], *(c[x] for x in OUTCOMES), c["aligned"], c["opposed"],
                   *(round(100 * c[x] / c["n"], 2) for x in ("aligned", "opposed", "quiet", "volatile")))


def main():
    folder = ROOT / "reports"
    with (folder / "m1_ftmo_position_signals.csv").open(encoding="utf-8") as f:
        signals = list(csv.DictReader(f))
    with (folder / "m1_ftmo_position_outcomes.csv").open(encoding="utf-8") as f:
        outcomes = {x["signal_utc"]: x for x in csv.DictReader(f)}
    events = list(disjoint_events(signals, outcomes))
    write_table(folder / "m1_ftmo_position_groups.csv",
                ("period", "group", "n", *OUTCOMES, "aligned", "opposed", "aligned_pct", "opposed_pct",
                 "quiet_pct", "volatile_pct"), summarize(events))
    print("Candidates, observed, non-overlapping:", len(signals), len(outcomes), len(events))


if __name__ == "__main__":
    main()
