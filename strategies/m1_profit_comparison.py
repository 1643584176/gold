"""Rank existing two-year ledgers by their minimum net profit, without changing signals."""
from collections import Counter
from statistics import median

from .m1_fixed_clock import read, write
from .m1_profit_verify import CHOICE, STEM

SOURCES = ("chain_incoming", "chain_timing", "early_runner", "entry_replay", "first_contest",
           "level_chain", "opening_value", "pivot_race", "round", "structure", "trend_audit",
           "trend_record", "two_attribution", "two_directions")


def score(daily, baseline):
    profit = sum(daily.values())
    delta = {d: v-baseline[d] for d, v in daily.items()}
    monthly = Counter()
    for d, v in delta.items():
        monthly[d[:7]] += v
    gain = sum(delta.values())
    return dict(net=profit, delta=gain, minus5=gain-sum(sorted(delta.values(), reverse=True)[:5]),
                minus_month=gain-max(monthly.values()), worst_removal=max(monthly, key=monthly.get),
                one_less_month=profit-max(sum(p for d, p in daily.items() if d[:7] == m) for m in monthly))


def run():
    baseline = read("base_recent_books")
    verified = read(STEM)["checks"]
    ranks = []
    for src in SOURCES:
        books = read(src+"_recent_0_books")
        if any(books.get(k) != row for k, row in baseline.items()):
            return None
        names = sorted({k.rsplit("-", 2)[0] for k in books})
        for m in names:
            if m == "base" and src != "pivot_race":
                continue
            rows = []
            for k, ref in baseline.items():
                key = m+k[4:]
                if key not in books:
                    return None
                daily = books[key][-1]
                if set(daily) != set(ref[-1]):
                    return None
                r = score(daily, ref[-1])
                if r["net"] != sum(a[3] for a in books[key][0]):
                    return None
                if src == "pivot_race" and m in ("base", CHOICE) and r["net"] != verified[key]["net"]:
                    return None
                rows.append(r)
                if k == "base-0-0":
                    default = r
            ranks.append(dict(source=src, mode=m, default=default,
                              minimum=min(r["net"] for r in rows),
                              median=median(r["net"] for r in rows),
                              gain_cases=sum(r["delta"] > 0 for r in rows),
                              ex5_cases=sum(r["minus5"] > 0 for r in rows),
                              ex_month_cases=sum(r["minus_month"] > 0 for r in rows),
                              minimum_after_month=min(r["one_less_month"] for r in rows)))
    ranks.sort(key=lambda r: -r["minimum"])
    print(len(ranks), ranks[0])
    return write("profit_comparison_recent", dict(scenarios=len(baseline), entries=ranks))


if __name__ == "__main__":
    print(run())
