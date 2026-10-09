"""Rainflow + Miner damage of a strain history, D = sum over cycles of count x range^m (stress in MPa).

Both measured and predicted strain go through the same steps: 4th-order Butterworth low-pass (filtfilt)
at fc, conversion to stress with E = 210 GPa, reduction to reversals, rainflow counting, and a 5 ppm
range gate that drops counting noise. D is a relative damage: no S-N constant is applied, so only
ratios D_pred / D_meas are reported.
"""
from multiprocessing import get_context

import numpy as np
import rainflow
from scipy.signal import butter, filtfilt

from data.runs import SAMPLE_RATE

E_MPA_PER_PPM = 210e3 * 1e-6
GATE_MPA = 5 * E_MPA_PER_PPM
CUTOFFS = (2, 5)  # low-pass cutoff fc, Hz
EXPONENTS = (3, 5)  # S-N slope m
CELLS = [(fc, m) for fc in CUTOFFS for m in EXPONENTS]
LOWPASS = {fc: butter(4, fc / (SAMPLE_RATE / 2), "low") for fc in CUTOFFS}


def cycles(strain_ppm, fc):
    """[(stress range in MPa, count)] of the rainflow cycles of one strain history at or above the gate, in rainflow
    order; a half cycle counts 0.5."""
    stress = filtfilt(*LOWPASS[fc], strain_ppm) * E_MPA_PER_PPM
    slope = np.diff(stress)
    reversal = np.r_[True, slope[1:] * slope[:-1] < 0, True]
    # rainflow counts in pure Python, which runs faster on Python floats than on NumPy scalars (same float64 values).
    return [(stress_range, count) for stress_range, _, count, _, _ in rainflow.extract_cycles(stress[reversal].tolist())
            if stress_range >= GATE_MPA]


def damage(strain_ppm, fc):
    """(D at m = 3, D at m = 5) of one strain history."""
    d3 = d5 = 0.0
    for stress_range, count in cycles(strain_ppm, fc):
        d3 += count * stress_range ** 3
        d5 += count * stress_range ** 5
    return d3, d5


def damage_table(strain):
    """strain [n, gauges] -> D [gauge, fc, m] over CUTOFFS x EXPONENTS."""
    D = np.zeros((strain.shape[1], len(CUTOFFS), len(EXPONENTS)))
    for g in range(strain.shape[1]):
        for k, fc in enumerate(CUTOFFS):
            D[g, k] = damage(strain[:, g], fc)
    return D


def measured_damage(strain, workers):
    """D_meas [run, gauge, fc, m] of the reference strain of every run."""
    with get_context("fork").Pool(workers) as pool:
        return np.array(pool.map(damage_table, strain))
