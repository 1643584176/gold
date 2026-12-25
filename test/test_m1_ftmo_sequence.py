import unittest

from strategies.m1_ftmo_sequence import Sequence


def bar(minute, op=3000, close=None, direction=0, gap=25, buy=False):
    close = op if close is None else close
    stamp = f"2026-01-05T10:{minute:02d}:00+00:00"
    return (stamp, op, max(op, close), min(op, close), close, 0.2, 0.2,
            (1, 2980) if buy else None, buy, None, direction, (3010, 2990), gap)


class SequenceTest(unittest.TestCase):
    def test_replacement_needs_a_new_signal_and_resets_all_risk_state(self):
        path = Sequence("combined")
        path.step(bar(0, direction=1))
        path.step(bar(1, close=4010))
        first = path.accounts[0]
        self.assertTrue(first.target_pending)
        self.assertEqual(len(path.accounts), 1)
        path.step(bar(2, op=4001, direction=-1))
        self.assertEqual(first.status, "target_reached")
        self.assertEqual(first.balance, 110007)
        self.assertEqual(first.book.side, 0)
        self.assertEqual(path.net, 10007)
        self.assertEqual(len(path.accounts), 1)
        path.step(bar(3))
        second = path.accounts[1]
        self.assertGreater(second.begin, first.end)
        self.assertEqual(path.net, 10007)
        self.assertEqual((second.balance, second.equity, second.midnight), (100000,) * 3)
        self.assertFalse(second.open_days or second.days or second.book.pending or second.book.side)
        self.assertEqual(second.max_daily, 0)
        path.step(bar(4, direction=-1))
        path.step(bar(5))
        self.assertEqual(second.book.side, -1)
        self.assertEqual(second.midnight, 100000)
        self.assertEqual(len(first.book.trades), 1)
        self.assertEqual(path.net, 10004.5)

    def test_gap_invalidates_target_without_reset(self):
        path = Sequence("breakout")
        path.step(bar(0, direction=1))
        path.step(bar(1, close=4010))
        path.step(bar(2, op=3999))
        path.step(bar(3))
        self.assertEqual(len(path.accounts), 1)
        self.assertEqual(path.accounts[0].balance, 109987)
        self.assertEqual(path.accounts[0].status, "pending")

    def test_no_renewal_after_failure(self):
        path = Sequence("breakout")
        path.step(bar(0, direction=1))
        path.step(bar(1))
        path.step(bar(2, op=2400))
        path.step(bar(3, direction=1))
        self.assertEqual(len(path.accounts), 1)
        self.assertEqual(path.accounts[0].status, "failed_daily")
        self.assertEqual(path.accounts[0].end, bar(2)[0])

    def test_time_alone_never_resets_an_account(self):
        path = Sequence("combined", start="2026-01-01")
        path.step(bar(0))
        path.step(("2026-10-23T21:59:00+00:00", *bar(1, direction=1)[1:]))
        path.step(("2026-10-23T22:00:00+00:00", *bar(2)[1:]))
        self.assertEqual(len(path.accounts), 1)
        self.assertFalse(path.accounts[0].book.pending or path.accounts[0].book.side)
        self.assertEqual(path.recent_base, 0)
        path.step(("2026-10-26T10:00:00+00:00", *bar(1, direction=1)[1:]))
        path.step(("2026-10-26T10:01:00+00:00", *bar(2)[1:]))
        self.assertEqual(len(path.accounts), 1)
        self.assertEqual(path.accounts[0].book.side, 1)
        self.assertEqual(path.net, -2.50)

    def test_filter_applies_only_to_breakout_entries(self):
        path = Sequence("filtered")
        path.step(bar(0, direction=1, gap=19))
        self.assertIsNone(path.accounts[0].book.pending)
        path.step(bar(1, direction=-1, gap=5, buy=True))
        self.assertEqual(path.accounts[0].book.pending, (bar(1)[0], 1, 2980))
        self.assertEqual(path.filtered, 1)
        other = Sequence("filtered")
        other.step(bar(0, direction=1, gap=20))
        self.assertEqual(other.accounts[0].source, "breakout")
