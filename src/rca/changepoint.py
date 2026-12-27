"""
src/rca/changepoint.py  —  Pure-numpy PELT change-point detection
No external dependencies (works offline on plant-floor laptops).

Key design: applies a rolling-mean smoother before PELT so that
high-frequency measurement noise is suppressed and only genuine
structural mean-shifts are returned.  Tuned parameters:
    smooth_window = 24 readings (2 hours at 5-min sampling)
    penalty       = 100  →  yields 3–6 breaks on this dataset
"""
from __future__ import annotations
import numpy as np
import pandas as pd


def _segment_cost(signal: np.ndarray) -> float:
    """Gaussian negative log-likelihood: n * log(variance)."""
    n = len(signal)
    if n < 2:
        return 0.0
    var = np.var(signal)
    return 0.0 if var < 1e-10 else n * np.log(var)


def detect_changepoints(
    signal: np.ndarray,
    penalty: float = 100.0,
    min_size: int = 10,
    smooth_window: int = 24,
) -> list[int]:
    """
    Run PELT on a smoothed version of `signal`.

    Returns a sorted list of breakpoint indices (1-based segment ends).
    The final element is always len(signal) — the PELT sentinel.
    Interior elements mark where the process structurally shifted level.

    Parameters
    ----------
    signal        : raw 1-D numpy array of process measurements
    penalty       : cost added per breakpoint; higher → fewer breaks
    min_size      : minimum observations per segment (avoids hairline breaks)
    smooth_window : rolling-mean window applied before PELT (samples)
    """
    if smooth_window > 1:
        signal = (
            pd.Series(signal.astype(float))
            .rolling(smooth_window, center=True, min_periods=1)
            .mean()
            .values
        )

    n = len(signal)
    if n < 2 * min_size:
        return [n]

    F = np.full(n + 1, np.inf)
    F[0] = -penalty
    R = np.zeros(n + 1, dtype=int)
    admissible = [0]

    for t in range(min_size, n + 1):
        costs = np.array([
            F[s] + _segment_cost(signal[s:t]) + penalty
            for s in admissible
        ])
        best = int(np.argmin(costs))
        F[t] = costs[best]
        R[t] = admissible[best]
        admissible = [
            s for s in admissible
            if F[s] + _segment_cost(signal[s:t]) <= F[t]
        ]
        if t + min_size <= n:
            admissible.append(t)

    bkps, t = [], n
    while t > 0:
        bkps.append(t)
        t = R[t]
    return sorted(set(bkps))


def segment_stats(
    signal: np.ndarray,
    timestamps: pd.Series,
    breakpoints: list[int],
) -> list[dict]:
    """
    Return per-segment statistics for a set of detected breakpoints.
    `signal` is always the ORIGINAL (un-smoothed) values.
    """
    segments = []
    prev_mean = None
    starts = [0] + breakpoints[:-1]

    for i, (s, e) in enumerate(zip(starts, breakpoints)):
        seg = signal[s:e]
        if not len(seg):
            continue
        mean = float(np.mean(seg))
        pct  = (round(100*(mean-prev_mean)/abs(prev_mean),2)
                if prev_mean is not None and abs(prev_mean) > 1e-9 else None)
        ts = timestamps.iloc
        segments.append({
            "segment_id":           i + 1,
            "start_idx":            int(s),
            "end_idx":              int(e),
            "start_time":           str(ts[s]),
            "end_time":             str(ts[min(e-1, len(timestamps)-1)]),
            "n":                    int(len(seg)),
            "mean":                 round(mean, 4),
            "std":                  round(float(np.std(seg)), 4),
            "min":                  round(float(np.min(seg)), 4),
            "max":                  round(float(np.max(seg)), 4),
            "pct_change_from_prev": pct,
        })
        prev_mean = mean
    return segments
