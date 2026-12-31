import unittest

from strategies.m1_execution import order
from strategies.m1_market import prefix
from strategies.m1_outside_exit import OutsideRoutes, ReservedRoutes, crossings, signals
from strategies.m1_outside_exit_review import independent
from test_m1_intraday_wave import day_with


ZONE = (320060, 320090)


def sample():
    return day_with([0, 0, 100, 85, 55, 62, 58, 40, 39, 30], start=355, n=11)


class OutsideExitTest(unittest.TestCase):
    def test_two_distinct_exits_and_prefix(self):
        day = sample()
        args = 1, 320030, ZONE, 0
        self.assertEqual(crossings(day, 1, 10, *args), dict(reached=3, back=4, lost=5))
        self.assertEqual(crossings(prefix(day, 4), 1, 4, *args), dict(reached=3, back=4, lost=None))
        self.assertEqual(independent(day, order(day, 1, 1), 10, ZONE, 0),
                         crossings(day, 1, 10, *args))

    def test_short_requires_ask_below_lower_and_above_or_at_upper(self):
        day = day_with([0, 0, -110, -111, -110, -80], n=7)
        result = crossings(day, 1, 6, -1, 319990, (319910, 319940), 0)
        self.assertEqual(result, dict(reached=4, back=5, lost=6))

    def test_exact_boundary_and_fee_can_prevent_arming(self):
        day = sample()
        day.q.close[2] = ZONE[1]
        args = day, 1, 10, 1, 320030, ZONE
        self.assertEqual(crossings(*args, 0)["reached"], 3)
        self.assertIsNone(crossings(*args, 30)["reached"])
        self.assertIsNone(crossings(*args, 40)["back"])

    def test_gap_ends_the_watch_even_if_price_recovers_later(self):
        day = sample()
        day.times[4:] += 5
        day.q.close[5] = 320200
        self.assertEqual(crossings(day, 1, 10, 1, 320030, ZONE, 0),
                         dict(reached=3, back=None, lost=None))

    def test_gap_across_both_price_edges_on_continuous_quotes(self):
        day = sample()
        day.q.close[3] = 320059
        self.assertEqual(crossings(day, 1, 10, 1, 320030, ZONE, 0),
                         dict(reached=3, back=4, lost=4))

    def test_one_entry_and_no_profile_for_unsupported_returns(self):
        events = {k: dict(k=k, side=1, width=500, state=s,
                          new=dict(lower=ZONE[0], upper=ZONE[1]))
                  for k, s in enumerate(("direct", "single", "opposite", "unclear", "separate", "overlap"))}
        paths = signals(events)
        self.assertEqual(paths["weave_apart"], paths["weave_lost"])
        self.assertEqual([t[2] for t in paths["weave_back"].values()], [None]*4+[ZONE]*2)

    def test_exit_at_open_beats_intrabar_stop_but_not_an_earlier_stop(self):
        day = sample()
        day.q.low[4] = 300000
        inputs = {1: (1, 500, ZONE)}
        tr = order(day, 1, 1)
        self.assertEqual(tr[4], 4)
        self.assertEqual(tr[5], tr[3])
        after = OutsideRoutes().execute(day, 1, 1, inputs=inputs, rule="back", cost=0)
        self.assertEqual(after[4:6], (4, int(day.q.op[4])))
        day.q.low[3] = 300000
        prior = OutsideRoutes().execute(day, 1, 1, inputs=inputs, rule="back", cost=0)
        self.assertEqual(prior[4:6], (3, prior[3]))

    def test_later_entries_and_defensive_schedule(self):
        day = sample()
        path = {"weave_back": {1: (1, 500, ZONE), 5: (-1, 500, None)}}
        m = "solo_weave_back"
        for builder, starts in ((OutsideRoutes(), [1, 5]), (ReservedRoutes(), [1])):
            _, (full, _, reduced, _, _) = builder(day, (order(day, 6, 1),), path, ("base", m))
            self.assertEqual([t[0] for t in full[m]], starts)
            self.assertEqual(full[m][0][4], 4)
            self.assertEqual([t[0] for t in reduced[m]], [5])

    def test_reserved_schedule_reopens_only_after_original_stop(self):
        day = sample()
        day.q.low[5] = 300000
        path = {"weave_back": {1: (1, 500, ZONE), 5: (-1, 500, None), 6: (-1, 500, None)}}
        m = "solo_weave_back"
        _, plans = ReservedRoutes()(day, (order(day, 6, 1),), path, ("base", m))
        self.assertEqual([t[0] for t in plans[0][m]], [1, 6])

    def test_disabling_an_exit_restores_original_position(self):
        day = sample()
        route = OutsideRoutes()
        args = day, 1, 1
        tr = route.execute(*args, inputs={1: (1, 500, ZONE)}, rule="lost", cost=0)
        self.assertEqual(tr[4], 5)
        unchanged = route.execute(*args, inputs={1: (1, 500, None)}, rule="lost", cost=0)
        self.assertEqual(unchanged[4], day.cutoff)


if __name__ == "__main__":
    unittest.main()
