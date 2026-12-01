import math
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Interval:
    lower: int
    upper: int
    mass: float


def shortest_interval(probabilities: np.ndarray, threshold: float) -> Interval:
    p = np.asarray(probabilities, dtype=np.float64)
    if p.ndim != 1 or p.size < 2 or not np.isfinite(p).all() or np.any(p < 0):
        raise ValueError('Expected finite nonnegative class probabilities')
    if not np.isclose(p.sum(), 1.0, rtol=1e-6, atol=1e-8):
        raise ValueError('Class probabilities must sum to one')
    if not math.isfinite(threshold) or not 0 <= threshold <= 1:
        raise ValueError('Threshold must lie in [0, 1]')
    for length in range(1, len(p) + 1):
        for lower in range(len(p) - length + 1):
            mass = float(p[lower:lower + length].sum())
            if mass + 1e-12 >= threshold:
                return Interval(lower + 1, lower + length, mass)
    raise ValueError('No interval meets the requested mass')


def nestedness_violations(probabilities: np.ndarray, thresholds: np.ndarray) -> list[tuple[float, float]]:
    ts = np.asarray(thresholds, dtype=float)
    if ts.ndim != 1 or np.any(np.diff(ts) < 0):
        raise ValueError('Thresholds must be ordered')
    intervals = [shortest_interval(probabilities, float(t)) for t in ts]
    return [(float(ts[i]), float(ts[i + 1])) for i in range(len(intervals) - 1)
            if not (intervals[i + 1].lower <= intervals[i].lower and intervals[i].upper <= intervals[i + 1].upper)]
