"""Describe the frozen ledger by price reversals. All labels are retrospective."""
from collections import Counter, defaultdict

from .m1_clock_audit import read
from .m1_directional import changes
from .m1_market import FILES
from .m1_utc_market import utc_stamp, write


def classify(bars, distance):
    """Return the longest alternating run without inferring a move across a quote gap."""
    bounds = [0]+[i for i in range(1, len(bars)) if bars[i][0] != bars[i-1][0]+1]+[len(bars)]
    sides, longest = set(), 0
    for a, b in zip(bounds, bounds[1:]):
        moves = [side for _, _, side in changes([p for _, p in bars[a:b]], distance)]
        sides.update(moves)
        longest = max(longest, len(moves))
    if longest >= 3:
        return "repeated"
    if longest == 2:
        return "both"
    if len(sides) == 2:
        return "separate"
    return "one" if longest else "small"


def study():
    coverage = read("audit")["coverage"]
    attribution = read("clock_attribution")
    data = {d: row["prior"] for period in ("early", "main")
            for d, row in attribution[period]["rows"].items()}
    bars = defaultdict(list)
    for path in FILES:
        with path.open(encoding="utf-8") as source:
            next(source)
            for line in source:
                if line[:10] < "2017":
                    continue
                stamp = utc_stamp(line[:25])
                d = stamp[:10]
                if d not in data:
                    continue
                minute = int(stamp[11:13])*60+int(stamp[14:16])
                if minute < coverage[d]["common"]:
                    bars[d].append((minute, round(float(line.split(",", 5)[4])*100)))
    results = {}
    for period in ("early", "main"):
        ledger = read("platform_"+period+"_books")["base-0-0"][-1]
        fills = read("platform_"+period+"_trades")
        cash, counts = defaultdict(Counter), Counter()
        for fill in fills:
            cash[fill["entry"][:10]][fill["side"]] += fill["pnl"]
            counts[fill["side"]] += 1
        rows = {}
        for d, pnl in ledger.items():
            if not bars[d] or sum(cash[d].values()) != pnl:
                print("Unmatched ledger day", d)
                return
            unit = (round(data[d]*20)+159)//160
            rows[d] = dict(pnl=pnl, long=cash[d][1], short=cash[d][-1], sides=len(cash[d]),
                           unit=unit, labels={str(n): classify(bars[d], n*unit) for n in (2, 4)})
        results[period] = dict(rows=rows, trades=counts)
    return write("direction_profit", results)


if __name__ == "__main__":
    print(study())
