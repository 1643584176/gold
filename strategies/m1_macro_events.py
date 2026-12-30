"""Historical event-time audit of XAUUSD M1. No orders or changes to the frozen clock."""
import csv
from collections import Counter, defaultdict
from datetime import datetime, timedelta, timezone
from functools import lru_cache
from statistics import median
from zoneinfo import ZoneInfo

import numpy as np

from .m1_execution import net, restore
from .m1_ftmo_breaks import load_schedule
from .m1_hold_value import read
from .m1_market import DATA, get_day, quote_index, save


NY = ZoneInfo("America/New_York")
LONDON = ZoneInfo("Europe/London")
# Hypothesis about the numeric labels in this particular export, not a broker setting.
SERVER = ZoneInfo("Europe/Helsinki")
CALENDAR = DATA/"m1_macro_calendar.csv"
SERIES = ("FOMC", "BoE", "CPI", "Jobs")
SPANS = (1, 5, 30)
MINUTE = timedelta(minutes=1)


def releases():
    with CALENDAR.open(encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            series = row["series"]
            local = datetime.fromisoformat(row["date"]+"T"+row["local_time"])
            bp = row["change_bp"]
            yield series, local.replace(tzinfo=LONDON if series == "BoE" else NY), int(bp) if bp else None


def clock(local, zone=SERVER):
    """Return the numerical file minute, without treating the CSV's zone suffix as proof."""
    label = local.astimezone(zone)
    return label.hour*60+label.minute


def window(day, start, width):
    """Use the preceding close for normalization. Require every observation in the block."""
    if day is None:
        return None
    i = int(day.times.searchsorted(start))
    end = i+width
    if (i < 1 or end > len(day.times) or day.times[i-1] != start-1 or
            day.times[end-1] != start+width-1):
        return None
    q = day.q
    before = int(q.close[i-1])
    move = int(q.close[end-1])-before
    spread = int(q.high[i:end].max())-int(q.low[i:end].min())
    return dict(bps=10000*spread/before, cents=spread, change=move)


def align(day, local):
    """Compare explicit clock hypotheses, never moving individual releases to fit a jump."""
    utc = clock(local, timezone.utc)
    choices = dict(raw=utc, fixed2=utc+120, fixed3=utc+180, europe=clock(local),
                   new_york=clock(local, NY)+420)
    values = {}
    for mode, minute in choices.items():
        bar = window(day, minute, 1)
        values[mode] = bar["bps"] if bar else None
    return values


def matching(local, stamps):
    """Same weekday, same local release time, up to two weeks on either side."""
    for n in (-2, -1, 1, 2):
        other = local+timedelta(weeks=n)
        if not "2020-01-02" <= other.date().isoformat() <= "2026-12-23":
            continue
        if all(abs(other.astimezone(timezone.utc)-s) > 60*MINUTE for s in stamps):
            yield other


def compare(local, market, stamps):
    controls = list(matching(local, stamps))
    out = {}
    for width in SPANS:
        day = market(local.date().isoformat())
        current = window(day, clock(local), width)
        near = {}
        for ref in controls:
            date = ref.date().isoformat()
            bar = window(market(date), clock(ref), width)
            if bar and bar["bps"] > 0:
                near[date] = bar["bps"]
        if not current or len(near) < 2:
            continue
        prior = window(day, clock(local)-width, width)
        out[width] = dict(current, controls=near, ratio=current["bps"]/median(near.values()),
                          prior=prior["bps"] if prior else None)
    return out


def exposure(row, regular, minute):
    """Overlap in the legacy ledger, not a counterfactual replay using corrected clocks."""
    def position(t):
        return int(t[11:13])*60+int(t[14:16])
    touched = row["touch"] is not None
    prior = touched and position(row["touch"]["bar"]) < minute
    crossing = any(position(t[0]) < minute <= position(t[1]) for t in regular)
    return dict(touched=touched, turn_loss=touched and row["cash"] < 0,
                winner=row["cash"] > row["risk"], crossing=crossing,
                prior=prior, exposed=prior and crossing,
                exposed_loss=prior and crossing and row["cash"] < 0)


def value_at(trades, j):
    """Regular plan realized cash plus net liquidation mark at close j (cents)."""
    settled = 0
    for t in trades:
        if t[0] > j:
            break
        if t[4] > j:
            return settled+int(t[7][j-t[0]])
        settled += net(t)
    return settled


def around(day, regular, minute):
    """A mark is unavailable if the requested minute or an intervening quote is absent."""
    seq = restore(day, regular)
    i = int(day.times.searchsorted(minute))
    if not seq or not i or i >= len(day.times) or day.times[i] != minute:
        return None
    return {key: value_at(seq, i+offset) if i+offset < len(day.times)
            and day.times[i-1] == minute-1 and day.times[i+offset] == minute+offset else None
            for key, offset in (("before", -1), ("first", 0), ("five", 4), ("thirty", 29))}


def clock_check(records):
    paired = [r["alignment"] for r in records if None not in r["alignment"].values()]
    alternate = [r["alignment"] for r in records if r["different_clock"]
                 and None not in r["alignment"].values()]
    return dict(n=len(paired), stronger=sum(a["europe"] > a["raw"] for a in paired),
                median_bps={k: median(a[k] for a in paired) for k in paired[0]} if paired else {},
                different=len(alternate), europe_higher=sum(a["europe"] > a["new_york"] for a in alternate))


def totals(records):
    metrics = {}
    for n in SPANS:
        bars = [r["windows"][n] for r in records if n in r["windows"]]
        if not bars:
            continue
        ratios = np.array([b["ratio"] for b in bars])
        prior = [b["bps"]/b["prior"] for b in bars if b["prior"]]
        rng = np.random.default_rng(20261229)
        draws = rng.choice(ratios, size=(10000, len(ratios)))
        metrics[n] = dict(n=len(bars), wider=sum(b["ratio"] > 1 for b in bars),
                          up=sum(b["change"] > 0 for b in bars),
                          down=sum(b["change"] < 0 for b in bars),
                          ratio=median(ratios.tolist()),
                          interval=np.quantile(np.median(draws, axis=1), [.025, .975]).tolist(),
                          cents=median(b["cents"] for b in bars),
                          bps=median(b["bps"] for b in bars),
                          normal=median(median(b["controls"].values()) for b in bars),
                          pre_ratio=median(prior) if prior else None)
    return metrics


def hours(market):
    rows = []
    for _, end, _ in load_schedule():
        date = end.date().isoformat()
        if not "2020-01-02" <= date <= "2026-12-23" or not end.hour:
            continue
        day = market(date)
        if day is not None:
            rows.append(dict(date=date, utc=clock(end, timezone.utc), aligned=clock(end),
                             last=int(day.times[-1])))
    return rows


def study():
    index = quote_index()

    @lru_cache(maxsize=48)
    def market(date):
        return get_day(date, index) if date in index else None

    events = list(releases())
    utc = [t.astimezone(timezone.utc) for _, t, _ in events]
    plans = read("reverse_signals_plans")
    baseline = {r["entry"][:10]: r for r in read("entry_payoff")["rows"] if r["entry"] >= "2020"}
    buckets, missing = defaultdict(list), []
    for series, local, bp in events:
        date = local.date().isoformat()
        day = market(date)
        if day is None:
            missing.append((date, series))
            continue
        regular = [t for t in plans[date]["base"] if t[0][11:16] >= "06:00"]
        row = baseline[date]
        if sum(r[3] for r in regular) != row["cash"]:
            print("Plan mismatch", date)
            return None
        event = dict(date=date, series=series, bp=bp, local=local.isoformat(),
                     utc=local.astimezone(timezone.utc).isoformat(), file_minute=clock(local),
                     different_clock=clock(local) != clock(local, NY)+420,
                     alignment=align(day, local), windows=compare(local, market, utc),
                     plan=exposure(row, regular, clock(local)))
        event["marks"] = around(day, regular, clock(local))
        event["final"] = row["cash"]
        if event["marks"] is None:
            print("Unable to restore event", date)
            return None
        buckets[series].append(event)
    result = {}
    for series, records in buckets.items():
        action = {}
        if series in ("FOMC", "BoE"):
            for name, sign in (("cut", -1), ("hold", 0), ("hike", 1)):
                action[name] = totals([r for r in records if np.sign(r["bp"]) == sign])
        result[series] = dict(all=totals(records), action=action, clock=clock_check(records), plan=Counter(
            name for r in records for name, value in r["plan"].items() if value))
    return dict(results=result, records=buckets, missing=missing, hours=hours(market))


if __name__ == "__main__":
    audit = study()
    if audit:
        for key in SERIES:
            print(key, audit["results"][key]["all"][1])
        print(save("macro_events", audit))
