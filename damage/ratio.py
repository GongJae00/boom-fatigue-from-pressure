"""The damage ratio R = sum D_pred / sum D_meas of an estimate against the reference strain.

Both sums run over the same runs and gauges, at one low-pass cutoff fc and S-N slope m, so the S-N constant cancels.
"""
import numpy as np

from damage.miner import CUTOFFS, EXPONENTS


def ratio(D_pred, D_meas, runs, gauges, fc, m):
    """R over the given runs and gauges at (fc, m), from damage tables D [run, gauge, fc, m]."""
    k, j = CUTOFFS.index(fc), EXPONENTS.index(m)
    runs = np.asarray(runs)
    return D_pred[runs][:, gauges, k, j].sum() / D_meas[runs][:, gauges, k, j].sum()
