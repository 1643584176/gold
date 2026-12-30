import unittest
from datetime import timedelta
from itertools import combinations

from strategies.m1_direction_ceiling import potential
from strategies.m1_execution import cut, net, order
from strategies.m1_market import parse_start, prefix, session
from strategies.m1_return_ceiling import ceiling, verify
from strategies.m1_return_structure import features, forecast, levels


def sample(moves, side=1, date="2024-06-03"):
    rows = []
    for i, move in enumerate(moves):
        opening = 2000+side*moves[max(0, i-1)]/100
        close = 2000+side*move/100
        rows.append([f"{date}T06:{i:02}:00+00:00", opening, max(opening, close),
                     min(opening, close), close, 1, 20])
    return session(rows)._replace(cutoff=len(rows)-1)


class StructureTest(unittest.TestCase):
    def test_last_confirmed_pair_and_first_loss_are_mirrored(self):
        for side in (1, -1):
            day = sample([0, 400, 250, 350, 405, 500, 395, 310, 245, 820], side)
            args = 1, 5, 8, side, 100, 950
            row = features(prefix(day, 9), *args)
            self.assertEqual(row, features(day, *args))
            floor, wall = row["levels"].values()
            self.assertEqual((floor["pivot"], floor["confirmed"], floor["price"]),
                             (2, 3, 200000+side*250))
            self.assertEqual((wall["pivot"], wall["confirmed"], wall["crossed"]), (1, 2, 4))
            self.assertEqual((wall["first_loss"], wall["loss"], wall["margin"]), (6, 5, -155))
            self.assertEqual((floor["first_loss"], floor["margin"]), (8, -5))

    def test_equal_price_is_not_a_break_and_gap_discards_old_levels(self):
        day = sample([0, 400, 250, 350, 450, 400, 250, 120])
        points = levels(day, 4, 6, 1, 100)
        self.assertIsNone(points["floor"]["first_loss"])
        self.assertEqual(points["breakout"]["first_loss"], 6)
        day.times[2:] += 1
        self.assertEqual(levels(day, 4, 6, 1, 100), {"floor": None, "breakout": None})

    def test_no_breakout_if_peak_never_exceeded_pre_entry_high(self):
        day = sample([0, 750, 100, 220, 610, 420, 390, 900])
        points = levels(day, 4, 6, 1, 100)
        self.assertEqual(points["floor"]["margin"], 290)
        self.assertIsNone(points["breakout"])

    def test_current_year_labels_do_not_change_its_forecasts(self):
        rows = [dict(date=d, value=y, unit=150, volatility=[1.], structure=[1., x],
                     forecast={}) for d, y, x in [
                         ("2018-06", 1, 0), ("2019-06", -2, 1),
                         ("2020-02", 3, 0), ("2020-12", 2, 1)]]
        forecast(rows)
        before = [r["forecast"].copy() for r in rows]
        rows[2]["value"] = -10000
        forecast(rows)
        self.assertEqual([r["forecast"] for r in rows], before)
        self.assertEqual([r["training"] for r in rows], [0, 1, 2, 2])
        self.assertEqual(before[0], {})
        self.assertEqual(before[-1]["mean"], -1500)


class CeilingTest(unittest.TestCase):
    def test_bound_keeps_early_target_marks_and_permits_omitted_losses(self):
        day = sample([0, 12000, -50, -50])
        trade = order(day, 1, 1)
        self.assertLess(net(trade), 0)
        self.assertEqual(potential((trade,)), (0, 238800))
        winner = cut(trade, 2)
        self.assertEqual(potential((trade, winner)), (net(winner), net(winner)))

    def test_optimum_matches_full_schedule_enumeration_including_resets(self):
        begin = parse_start("2024-06-03")
        records, events = [], []
        for n in range(20):
            now = begin+timedelta(days=n)
            partial, final = (15000, 0) if n in (0, 7) else (0, 9500) if n < 10 else (0, 0)
            day = sample([0, partial, final, final], date=now.date().isoformat())
            base = (order(day, 1, 1),)
            flat = base
            if n in (0, 2, 7):
                events.append(day.date)
                flat = (cut(base[0], 2),)
            records.append((day, now, base, flat))
        result = ceiling(records, begin)
        bounds = [tuple(map(max, zip(potential(base), potential(flat))))
                  for _, _, base, flat in records]
        self.assertEqual(result, ceiling(records, begin, potential=bounds))
        for offset, row in enumerate(result["offsets"]):
            possible = []
            for k in range(len(events)+1):
                for chosen in combinations(events, k):
                    plan = verify(records, begin+timedelta(days=offset), chosen)
                    if plan:
                        possible.append((sum(r[2] == "target_reached" for r in plan), -k))
            self.assertEqual((row["passed"], -len(row["exits"])), max(possible))
        self.assertEqual(result["offsets"][0]["passed"], 2)
        self.assertEqual(result["windows"][0], 7)


if __name__ == "__main__":
    unittest.main()
