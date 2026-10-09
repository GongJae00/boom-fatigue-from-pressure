"""R_min reference strain: the measured strain with only short electrical spikes removed.

Rule, fixed before any damage ratio was computed. A candidate cluster on a gauge is a run of samples whose excursion
from the 15-sample rolling median exceeds the candidate threshold below, with gaps of one sample merged.
At the cluster's largest excursion t, the cluster is removed only if its width is at most 3 samples and
  - gauge 3 and the other boom both show a spike within t +- 1 sample (common mode), or
  - a pressure or gyro channel shows a spike of width <= 2 within t +- 1 sample (sensor-wide), or
  - the valves have been at rest for at least 3 s.
Removed samples are replaced by the rolling median. Wider excursions, such as boom oscillation peaks,
are always kept: the width gate is what keeps a clean 2 Hz sine untouched, although the candidate
threshold alone flags about half of its samples. The candidate threshold is therefore never used as a
despiker on its own.
"""
import numpy as np
import pandas as pd

from data.runs import GAUGE3, GAUGES, GYROS, LIFT_GAUGES, PRESSURES, SAMPLE_RATE, VALVE_COMMANDS

MEDIAN_WINDOW = 15  # samples
WITNESSES = PRESSURES + GYROS


def rolling_median(x):
    return pd.Series(x).rolling(MEDIAN_WINDOW, center=True, min_periods=1).median().values


def candidates(excursion):
    """Samples whose excursion e = x - rolling median exceeds 5 x 1.4826 x rolling median|e| + 1 ppm."""
    e = pd.Series(excursion)
    local_scale = 1.4826 * e.abs().rolling(MEDIAN_WINDOW, center=True, min_periods=1).median().clip(lower=1e-9)
    return (e.abs() > 5 * local_scale + 1.0).values


def rest_mask(signals):
    """Samples after both valve commands have held their run mode (neutral) for at least 3 s."""
    neutral = np.ones(len(signals[VALVE_COMMANDS[0]]), bool)
    for c in VALVE_COMMANDS:
        u = signals[c]
        neutral &= u == pd.Series(u).mode()[0]
    run_start = np.maximum.accumulate(np.where(neutral, 0, np.arange(len(neutral)) + 1))
    held = np.arange(1, len(neutral) + 1) - run_start
    return held >= int(3 * SAMPLE_RATE)


def width(excursion, t):
    """Contiguous samples around t with the sign of excursion[t] and at least half its size (cap 30 per side)."""
    sign, half = np.sign(excursion[t]), 0.5 * abs(excursion[t])
    lo = t
    while lo - 1 >= 0 and sign * excursion[lo - 1] >= half and t - lo < 30:
        lo -= 1
    hi = t
    while hi + 1 < len(excursion) and sign * excursion[hi + 1] >= half and hi - t < 30:
        hi += 1
    return hi - lo + 1


def noise_scale(excursion, rest):
    """Robust noise scale of a channel in a run, from rest samples when there are enough; floor 0.2."""
    e = excursion[rest] if rest.sum() > 50 else excursion
    return max(1.4826 * np.median(np.abs(e)), 0.2)


def spike_near(excursion, sigma, t, max_width):
    """A >= 5 sigma excursion of width <= max_width at the largest |excursion| within t - 1 .. t + 1."""
    lo = max(t - 1, 0)
    j = lo + int(np.argmax(np.abs(excursion[lo:t + 2])))
    return abs(excursion[j]) >= 5 * sigma and width(excursion, j) <= max_width


def reference_strain(signals):
    """R_min strain [n, 4] for gauges 1, 2, 4, 5 of one run; `signals` maps channel name to samples."""
    rest = rest_mask(signals)
    median, excursion, sigma = {}, {}, {}
    for c in GAUGES + [GAUGE3] + WITNESSES:
        median[c] = rolling_median(signals[c])
        excursion[c] = signals[c] - median[c]
        sigma[c] = noise_scale(excursion[c], rest)

    out = []
    for g in GAUGES:
        y = signals[g].copy()
        e = excursion[g]
        other_boom = [GAUGES[1]] if GAUGES.index(g) in LIFT_GAUGES else [GAUGES[i] for i in LIFT_GAUGES]

        flagged = np.flatnonzero(candidates(e))
        starts = np.r_[0, np.flatnonzero(np.diff(flagged) > 2) + 1]
        for members in np.split(flagged, starts[1:]):
            if len(members) == 0:
                continue
            t = members[np.argmax(np.abs(e[members]))]
            if width(e, t) > 3:
                continue
            common_mode = (spike_near(excursion[GAUGE3], sigma[GAUGE3], t, 3)
                           and any(spike_near(excursion[o], sigma[o], t, 3) for o in other_boom))
            sensor_wide = any(spike_near(excursion[c], sigma[c], t, 2) for c in WITNESSES)
            if common_mode or sensor_wide or rest[t]:
                y[members] = median[g][members]
        out.append(y)
    return np.c_[out].T
