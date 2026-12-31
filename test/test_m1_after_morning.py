import unittest
from unittest.mock import patch

import numpy as np

from strategies.m1_after_morning import compare, confirmation, settled
from strategies.m1_after_morning_review import path
from strategies.m1_bollinger_replay import matches_sessions
from strategies.m1_accounts import TARGET
from strategies.m1_execution import cut, net, order
from strategies.m1_market import Day, QuoteBlock, prefix
from strategies.m1_target_pairs import record


def session():
    minutes = np.arange(335, 400)
    price = np.full(len(minutes), 200000)
    stamps = [f"2026-12-02T{m//60:02}:{m%60:02}:00+00:00" for m in minutes]
    quotes = QuoteBlock(stamps, price.copy(), price+1, price-1, price.copy(), price*0+20)
    return Day("2026-12-02", quotes, minutes, len(minutes)-1, stamps[-1])


class AfterMorningTest(unittest.TestCase):
    def test_same_signal_crosses_a_near_target_but_not_a_distant_one(self):
        day = session()
        day.q.close[29] += 400
        day.q.op[30] += 400
        trade = order(day, 25, 1)
        short = cut(trade, 30)
        for seq, need, trigger in ((short, 6000, True), (trade, 8000, False)):
            actual = dict(side=1, price=trade[2], stop=trade[3], pnl=net(seq),
                          balance=TARGET-need+net(seq), exit=day.q.stamps[seq[4]])
            self.assertEqual(record(day, trade, actual)["trigger"], trigger)
            actual["exit"] = day.q.stamps[29]
            self.assertIsNone(record(day, trade, actual))

    def test_count_price_crossings_without_future_returns(self):
        for s in (1, -1):
            day = session()
            day.q.close[20:25] += s*np.array([-2, 1, 0, -1, 1])
            for i, expected in enumerate(("unreached", "first", "back", "back", "repeated")):
                info = path(prefix(day, 21+i), 20, s, 200000)
                self.assertEqual(info["state"], expected)
            self.assertEqual(len(info["visits"]), 2)
            self.assertEqual(len(info["returns"]), 1)
            day.times[23:] += 3
            self.assertEqual(path(prefix(day, 25), 20, s, 200000)["state"], "unknown")

    def test_only_actual_early_orders_can_change_direction(self):
        day = session()
        main = order(day, 25, -1)
        for base in ((main,), (cut(order(day, 1, -1), 10), main)):
            paths, _ = compare(day, base, False)
            self.assertTrue(all(seq is base for seq in paths.values()))

    def test_stop_after_scheduled_exit_does_not_relabel_the_trade(self):
        day = session()
        day.q.low[10] -= 1500
        early = cut(order(day, 1, 1), 10)
        paths, note = compare(day, (early, order(day, 25, -1)), False)
        self.assertEqual((note["reason"], note["group"]), ("scheduled", "loss"))
        self.assertEqual(paths["scheduled"][1][:2], (25, 1))
        self.assertIs(paths["all"], paths["scheduled"])
        self.assertIs(paths["stopped"], paths["base"])

    def test_stop_before_scheduled_exit_and_reversed_short(self):
        day = session()
        day.q.high[9] += 1500
        early = order(day, 1, -1)
        paths, note = compare(day, (early, order(day, 25, 1)), False)
        self.assertEqual((note["reason"], early[4]), ("stopped", 9))
        self.assertEqual(paths["stopped"][1][:2], (25, -1))
        self.assertIs(paths["scheduled"], paths["base"])
        self.assertIs(paths["all"], paths["stopped"])
        self.assertIsNone(settled(prefix(day, 8), 1, -1))

    def test_early_gain_known_without_regular_or_later_quotes(self):
        day = session()
        day.q.op[10] += 100
        early = cut(order(day, 1, 1), 10)
        day.q.low[25:] -= 1200
        paths, note = compare(day, (early, order(day, 25, -1)), False)
        self.assertEqual(note["group"], "gain")
        self.assertEqual(paths["scheduled"][1][4], 25)
        self.assertEqual(paths["base"][1][4], day.cutoff)

    def test_wait_skips_a_touch_and_rebuilds_after_the_first_strict_close(self):
        day = session()
        day.q.close[27] -= 20
        early = cut(order(day, 1, 1), 10)
        paths, _ = compare(day, (early, order(day, 25, -1)), False)
        self.assertEqual(paths["wait"][1][:2], (28, -1))
        self.assertEqual(paths["flat"], (early,))
        self.assertIsNone(confirmation(prefix(day, 27), 25, -1, 200000))
        day.times[28:] += 2
        self.assertIsNone(confirmation(day, 25, -1, 200000))

    def test_confirmed_at_signal_preserves_original_stop_and_schedule(self):
        day = session()
        day.q.close[24] += 20
        base = (cut(order(day, 1, -1), 10), order(day, 25, 1))
        paths, _ = compare(day, base, False)
        self.assertIs(paths["wait"], base)
        day.q.close[24] -= 20
        day.q.close[day.cutoff-1] += 100
        self.assertIsNone(confirmation(day, 25, 1, 200000))

    @patch("strategies.m1_bollinger_replay.get_day")
    def test_omitted_date_must_be_calendar_closed(self, get_day):
        index = dict.fromkeys(("2026-12-24", "2026-12-25", "2026-12-28"))
        dates = list(index)[::2]
        args = (dates, index, "2026-12-24", "2026-12-29")
        get_day.return_value = session()
        self.assertFalse(matches_sessions(*args))
        get_day.return_value = session()._replace(cutoff=0)
        self.assertTrue(matches_sessions(*args))
        self.assertFalse(matches_sessions(dates[::-1], *args[1:]))
        self.assertFalse(matches_sessions(dates+["2026-12-29"], *args[1:]))
