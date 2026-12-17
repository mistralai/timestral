"""Optional, causal preprocessing of one water-quality series on a fixed time grid."""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class WaterGrid:
    starts: np.ndarray
    median: np.ndarray
    fraction_observed: np.ndarray
    censored_count: np.ndarray
    rejected_count: np.ndarray


def prepare_water(
    times, values, *, start, stop, interval, expected, censored=None, drift=None, max_change=None, flatline=None
) -> WaterGrid:
    """Aggregate [start, stop) into complete intervals. Use consistent datetime64 units.

    expected is the planned samples per interval. drift is an independently measured
    additive sensor bias per reading. Censored measurements are counted separately.
    """
    t = np.asarray(times)
    x = np.asarray(values, dtype=float).copy()
    if t.ndim != 1 or t.shape != x.shape or np.any(t[1:] <= t[:-1]) or not np.isfinite(t).all():
        raise ValueError("times must be finite, increasing and aligned with values")
    if interval <= 0 or stop <= start or expected < 1 or (stop - start) % interval != 0:
        raise ValueError("use complete positive intervals and a positive expected count")
    if (max_change is not None and max_change <= 0) or (flatline is not None and flatline < 2):
        raise ValueError("max_change must be positive and flatline must be at least two")
    flags = np.zeros(x.shape, dtype=bool) if censored is None else np.asarray(censored, dtype=bool)
    if flags.shape != x.shape:
        raise ValueError("censored must match values")
    if drift is not None:
        x -= np.asarray(drift, dtype=float)
    starts = np.arange(start, stop, interval)
    idx = np.searchsorted(starts, t, side="right") - 1
    inside = (t >= start) & (t < stop)
    usable = inside & ~flags & np.isfinite(x)
    rejected = np.zeros_like(usable)
    if flatline is not None or max_change is not None:
        previous = None
        run = 0
        for i in np.flatnonzero(usable):
            run = run + 1 if i and usable[i - 1] and x[i] == x[i - 1] else 1
            if (
                flatline is not None
                and run >= flatline
                or max_change is not None
                and previous is not None
                and abs(x[i] - previous) > max_change
            ):
                rejected[i] = True
            else:
                previous = x[i]

    def count(mask):
        return np.bincount(idx[mask], minlength=len(starts))

    if np.any(count(inside) > expected):
        raise ValueError("more samples than expected in an interval")
    valid = usable & ~rejected
    counts = count(valid)
    samples = x[valid]
    median = np.full(len(starts), np.nan)
    offset = 0
    for i in np.flatnonzero(counts):
        median[i] = np.median(samples[offset : offset + counts[i]])
        offset += counts[i]
    return WaterGrid(starts, median, counts / expected, count(inside & flags), count(rejected))
