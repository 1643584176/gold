"""Compare two consecutive hours with the same UTC minutes of the previous session."""
import numpy as np

from .m1_distribution_shift import FirstDirection, experiment


def votes(delta):
    above = int(np.count_nonzero(delta > 0))
    below = int(np.count_nonzero(delta < 0))
    return int(above > 30)-int(below > 30), (above, below)


class ClockFlip(FirstDirection):
    lookback = 1

    @staticmethod
    def snapshot(day):
        return day.times[:day.cutoff].copy(), day.q.close[:day.cutoff].copy()

    def decision(self, day, k):
        if not self.history or k < 120 or k >= day.cutoff:
            return 0, {}
        previous, (times, closes) = self.history[-1]
        end = int(day.times[k])
        required = np.arange(end-120, end)
        i = int(times.searchsorted(end-120))
        if (not np.array_equal(day.times[k-120:k], required)
                or not np.array_equal(times[i:i+120], required)):
            return 0, {}
        paired = day.q.close[k-120:k]-closes[i:i+120]
        first, early = votes(paired[:60])
        second, late = votes(paired[60:])
        if first*second != -1:
            return 0, {}
        return second, dict(previous=previous, early_votes=early, late_votes=late)


if __name__ == "__main__":
    experiment("clock_flip", ClockFlip)
