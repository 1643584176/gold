import unittest
from datetime import datetime, timedelta

from strategies.m1_execution import cut, net, order
from strategies.m1_market import prefix, session
from strategies.m1_recover31 import Audit
from strategies.m1_stop_imbalance import MODES, alternatives, moves


def sample(sign=1, missing=None):
    start = datetime.fromisoformat("2026-12-22T05:58:00+00:00")
    day = session([[(start+timedelta(minutes=i)).isoformat(), 2000, 2001, 1999, 2000, 1, 20]
                   for i in range(100) if i != missing])
    day.q.low[6] = 198000
    day.q.close[7] -= sign*80
    day.q.close[8] -= sign*30
    day.q.close[9:37] += sign*20
    return day._replace(cutoff=len(day.times)-1)


def base(day, k=40):
    return cut(order(day, 1, 1), 2), order(day, 4, 1), order(day, k, 1)


class ImbalanceTest(unittest.TestCase):
    def test_exact_window_excludes_stop_bar_and_later_quotes(self):
        for sign in (1, -1):
            day = sample(sign)
            day.q.close[6] = 198000
            day.q.close[37] = 201000
            self.assertEqual(moves(day, 6), (20*sign, -1400*sign))
            self.assertEqual(moves(prefix(day, 37), 6), moves(day, 6))
            self.assertIsNone(moves(prefix(day, 36), 6))

    def test_missing_minute_or_early_signal_never_moves_entry_forward(self):
        for day, k in ((sample(missing=7), 40), (sample(missing=36), 40), (sample(), 36)):
            ref = base(day, k)
            plans = alternatives(day, ref, {}, MODES)
            self.assertTrue(all(seq is ref for seq in plans.values()))

    def test_zero_or_matching_sign_and_absent_second_keep_base(self):
        for steps in ((0, 0, 0), (-80, -40, 0), (30, 70, 20), (20, 40, 60)):
            day = sample()
            day.q.close[7:9] = [200000+x for x in steps[:2]]
            day.q.close[9:37] = 200000+steps[2]
            ref = base(day)
            self.assertTrue(all(s is ref for s in alternatives(day, ref, {}, MODES).values()))
        info = {}
        alternatives(day, ref[:2], info, MODES)
        self.assertEqual(info["skip"], "no_second")

    def test_conflict_preserves_head_time_and_unaffected_mode(self):
        for sign, mode in ((1, "squares"), (-1, "drift")):
            day = sample(sign)
            ref = base(day)
            info = {}
            plans = alternatives(day, ref, info, MODES)
            self.assertEqual(info["changed"], mode)
            self.assertTrue(all(seq is ref for key, seq in plans.items() if key != mode))
            new = plans[mode]
            self.assertIs(new[0], ref[0])
            self.assertIs(new[1], ref[1])
            self.assertEqual(new[2][:2], (40, -1))
            self.assertGreater(new[2][3], new[2][2])
            audit = Audit(day.date)
            self.assertTrue(audit.step(day, ref, new, info["entry"]))
            self.assertEqual(audit.fills[day.date]["side"], -1)

    def test_new_stop_rebuilds_third_or_removes_stale_third(self):
        day = sample()
        day.q.op[0] = 200500
        day.q.high[48] = 202000
        day.q.high[64] = day.q.close[64] = 200200
        ref = base(day)
        info = {}
        new = alternatives(day, ref, info, MODES)["squares"]
        self.assertEqual([t[0] for t in new], [1, 4, 40, 65])
        self.assertEqual(info["later_delta"], net(new[3]))
        self.assertEqual(info["second_delta"]+info["later_delta"], sum(map(net, new))-sum(map(net, ref)))
        restored = alternatives(day, new, {}, MODES)["drift"]
        self.assertEqual([t[0] for t in restored], [1, 4, 40])
