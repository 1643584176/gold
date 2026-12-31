"""Closed MT5 bars for direction, M15 triggers and M5 invalidations. Prices in cents."""
from typing import NamedTuple

import numpy as np

from .m1_execution import cut, order, valid
from .m1_market import DATA


class Bars(NamedTuple):
    end: np.ndarray
    high: np.ndarray
    low: np.ndarray
    close: np.ndarray


def read_bars(tf, minutes):
    path = DATA/"market"/f"XAUUSD_{tf}_2016_2026.csv"
    values = np.loadtxt(path, delimiter=",", skiprows=1, usecols=(0, 2, 3, 4),
                        dtype="U16,f8,f8,f8", encoding="utf-8")
    end = values["f0"].astype("datetime64[m]").astype(np.int64)+minutes
    return Bars(end, *(np.rint(values[k]*100).astype(np.int64) for k in ("f1", "f2", "f3")))


def windows(x, n, op):
    view = np.lib.stride_tricks.sliding_window_view(x, n)
    return np.r_[np.full(n-1, np.nan), op(view, axis=1)]


def ema(x, n, initial=None):
    level = x[0] if initial is None else initial
    alpha = 2/(n+1)
    result = np.empty(len(x))
    for i, value in enumerate(x.tolist()):
        level += alpha*(value-level)
        result[i] = level
    return result


def cross(x):
    prev = np.r_[0, x[:-1]]
    return np.where((x > 0) & (prev <= 0), 1, np.where((x < 0) & (prev >= 0), -1, 0))


def macd(x, params=(36, 37, 8)):
    fast, slow, signal = params
    dif = ema(x, fast)-ema(x, slow)
    return dif-ema(dif, signal)


def kd(b):
    low, high = windows(b.low, 9, np.min), windows(b.high, 9, np.max)
    rsv = np.divide(100*(b.close-low), high-low, out=np.full(len(low), 50.0), where=high > low)
    k = ema(rsv, 5, 50.0)  # 1/3 smoothing on K and D
    return cross(k-ema(k, 5, 50.0))


def fan(b):
    c = b.close
    short, long = windows(c, 20, np.mean), windows(c, 60, np.mean)
    prev = np.r_[c[0], c[:-1]]
    atr = windows(np.maximum(b.high, prev)-np.minimum(b.low, prev), 14, np.mean)
    width = np.maximum.reduce([c, short, long])-np.minimum.reduce([c, short, long])
    near = windows(width <= atr/2, 5, np.any)
    gap = short-long
    ready = (np.r_[0, near[:-1]] == 1) & (np.diff(abs(gap), prepend=0) > 0)
    return np.where(ready & ((c-short)*gap > 0), np.sign(gap), 0)


def align(source, values, end):
    index = source.end.searchsorted(end, side="right")-1
    return np.where(index >= 0, values[np.maximum(index, 0)], 0)


class Signals:
    def __init__(self, frames):
        self.five, self.bar, hour, daily = frames
        b, f = self.bar, self.five
        c = b.close
        self.kd = kd(f)
        self.bottom, self.top = windows(f.low, 21, np.min), windows(f.high, 21, np.max)
        self.fan = fan(b)
        self.dayfan = align(daily, fan(daily), b.end)
        self.trend = []
        self.momentum = []
        for h in (hour, daily):
            self.trend.append(align(h, np.sign(h.close-windows(h.close, 20, np.mean)), b.end))
            self.momentum.append(align(h, np.sign(macd(h.close)), b.end))
        self.hist = macd(c)
        self.cross = cross(self.hist)
        self.standard = cross(macd(c, (12, 26, 9)))
        upper = np.r_[np.nan, windows(b.high, 21, np.max)[:-1]]
        lower = np.r_[np.nan, windows(b.low, 21, np.min)[:-1]]
        self.box = np.where(c > upper, 1, np.where(c < lower, -1, 0))
        travel = windows(abs(np.diff(c, prepend=c[0])), 21, np.sum)
        self.flat = np.r_[np.zeros(21, bool), 4*abs(c[21:]-c[:-21]) <= travel[21:]]

    def entries(self, i):
        x, box, std = int(self.cross[i]), int(self.box[i]), int(self.standard[i])
        if std:
            yield "standard", std
        if x:
            yield "raw", x
        for s in {x, box}-{0}:
            if self.fan[i] == s:
                yield "no_htf", s
            if all(t[i] == s for t in self.trend):
                if x == s:
                    yield "cross", s
                if box == s:
                    yield "break", s
                    if s*self.hist[i] > 0:
                        yield "filtered", s
                yield "trend", s
                yield "no_fan", s
                if self.dayfan[i] == s:
                    yield "daily", s
                    yield "patient_daily", s
                if self.fan[i] == s:
                    for mode in ("full", "either", "plain", "hold", "kd", "platform",
                                 "patient", "patient_either"):
                        yield mode, s
                    if x == s:
                        yield "fan_cross", s
                        yield "patient_cross", s
                    if box == s:
                        yield "fan_break", s
                        yield "patient_break", s
            if self.fan[i] == s and all(t[i] == s for t in self.momentum):
                yield "htf_macd", s

    def exits(self, s, start, end):
        """Freeze the last M5 box at entry. Watch KD for the first three new bars."""
        f = self.five
        a, z = f.end.searchsorted([start, end], side="right")
        edge = self.bottom[a-1] if s > 0 else self.top[a-1]
        broken = np.flatnonzero(s*(f.close[a:z]-edge) < 0)
        turned = np.flatnonzero(self.kd[a:min(a+3, z)] == -s)
        platform = int(f.end[a+broken[0]]) if broken.size else end
        flip = int(f.end[a+turned[0]]) if turned.size else end
        return dict(platform=platform, kd=flip, either=min(platform, flip),
                    both=max(platform, flip))

    def plans(self, day, counts, modes=None):
        modes = modes or MODES+FOLLOWUP
        midnight = int(np.datetime64(day.date, "m").astype(int))
        end = midnight+int(day.times[day.cutoff])
        b = self.bar
        first, last = b.end.searchsorted([midnight+15, end])
        paths, guards = {m: [] for m in modes}, {m: () for m in modes}
        for i in range(first, last):
            if not (self.cross[i] or self.box[i] or self.standard[i]):
                continue
            k = int(day.times.searchsorted(b.end[i]-midnight))
            if not 0 < k < day.cutoff:
                continue
            if day.q.close[k-1] != b.close[i]:
                counts["mismatch"] += 1
            for label, trigger in (("raw", self.cross), ("standard", self.standard)):
                if trigger[i]:
                    counts[label] += 1
                    counts[label+"_flat"] += int(self.flat[i])
            cache = {}
            for mode, side in self.entries(i):
                if mode not in paths:
                    continue
                regular = day.times[k] >= 360 and not guards[mode]
                free = not paths[mode] or k > paths[mode][-1][4]
                if not (regular or free):
                    continue
                key = side, mode == "standard"
                if key not in cache:
                    tr = order(day, k, side)
                    turns = self.standard if key[1] else self.cross
                    hits = np.flatnonzero(turns[i+1:last] == -side)
                    flip = int(b.end[i+1+hits[0]]) if hits.size else end
                    exits = self.exits(side, midnight+int(day.times[k]), end)
                    cache[key] = tr, flip, exits
                tr, flip, exits = cache[key]
                if not valid(tr):
                    counts["invalid"] += 1
                    continue
                if mode in FOLLOWUP:
                    due = exits["either" if mode == "patient_either" else "both"]
                else:
                    check = "both" if mode in BOTH else mode
                    due = end if mode == "hold" else min(flip, exits.get(check, end))
                j = int(day.times.searchsorted(due-midnight))
                if j <= k:
                    return None
                if j <= tr[4] and j < day.cutoff:
                    tr = cut(tr, j)
                if regular:
                    guards[mode] = (tr,)
                if free:
                    paths[mode].append(tr)
        return paths, guards


BOTH = ("full", "daily", "no_htf", "htf_macd", "fan_cross", "fan_break", "no_fan")
MODES = BOTH+("either", "plain", "hold", "kd", "platform", "raw", "standard",
              "cross", "break", "filtered", "trend")
FOLLOWUP = ("patient", "patient_daily", "patient_cross", "patient_break", "patient_either")
FRAMES = (("M5", 5), ("M15", 15), ("H1", 60), ("D1", 1440))
