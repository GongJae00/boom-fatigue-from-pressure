"""The statics model: at a fixed pose, static equilibrium makes the strain of gauge j affine in the four chamber
pressures, eps_j = sum_i g_ij(theta) p_i + h_j(theta), with the coefficients g_ij and the pose term h_j functions of the
two boom angles theta. No payload enters: the payload's moment is carried by the cylinder forces.

g_ij and h_j are expanded in cos and sin of the two boom angles and of their difference. Calibration estimates the
expansion coefficients from measured strain, one ridge model per gauge.

The inputs are standardized once with the mean and sd over all 108 runs; pressures and angles need no gauge, so this
scaling is available wherever the model is used. A calibration uses only the sums n, sum z, sum z z^T, sum y and
sum z y^T of its runs, so thousands of calibration draws reuse one pass over the data. It standardizes with the
calibration runs' own sd (+1e-9 on the raw scale) and fits a ridge with alpha = 1e-3, identical to sklearn's Ridge on
StandardScaler output with an unpenalized intercept.
"""
from dataclasses import dataclass

import numpy as np

from data.runs import INCLINOMETERS, PRESSURES

ALPHA = 1e-3


def pose_basis(signals):
    """[1, cos t1, sin t1, cos t2, sin t2, cos(t2 - t1), sin(t2 - t1)] of the two boom angles."""
    t1, t2 = (np.deg2rad(signals[c]) for c in INCLINOMETERS)
    return np.c_[np.ones_like(t1), np.cos(t1), np.sin(t1), np.cos(t2), np.sin(t2), np.cos(t2 - t1), np.sin(t2 - t1)]


def statics_inputs(signals):
    """The 34 inputs [n, 34] of one run: each chamber pressure times each pose term (the expansion of g_ij p_i), then
    the six non-constant pose terms (h_j)."""
    pose = pose_basis(signals)
    P = np.c_[[signals[c] for c in PRESSURES]].T
    return np.c_[(P[:, :, None] * pose[:, None, :]).reshape(len(pose), -1), pose[:, 1:]]


@dataclass
class StaticsModel:
    inputs: list  # pool-standardized inputs per run, [n_i, p]
    sums: list  # per run: n, s1 = sum z, S2 = sum z z^T, sy = sum y, Szy = sum z y^T
    pool_sd: np.ndarray  # raw-scale sd of each input column over all runs

    def calibrate(self, runs):
        """The coefficients (beta [p, gauges], intercept [gauges]) calibrated on the listed runs, acting on
        pool-standardized inputs."""
        sums = [self.sums[i] for i in runs]
        n = sum(r["n"] for r in sums)
        s1 = sum(r["s1"] for r in sums)
        S2 = sum(r["S2"] for r in sums)
        sy = sum(r["sy"] for r in sums)
        Szy = sum(r["Szy"] for r in sums)
        z_mean, y_mean = s1 / n, sy / n
        C = S2 - n * np.outer(z_mean, z_mean)
        c_zy = Szy - n * np.outer(z_mean, y_mean)

        scale = np.sqrt(np.clip(np.diag(C) / n, 0, None)) + 1e-9 / self.pool_sd
        A = C / np.outer(scale, scale) + ALPHA * np.eye(len(z_mean))
        beta = np.linalg.solve(A, c_zy / scale[:, None]) / scale[:, None]
        return beta, y_mean - z_mean @ beta

    def strain(self, run, coefficients):
        """Predicted strain [n, gauges] of one run under calibrated coefficients."""
        beta, intercept = coefficients
        return self.inputs[run] @ beta + intercept


def statics_model(inputs, strain):
    """The statics model on per-run inputs [n_i, p], with the reference strain [n_i, gauges] it is calibrated to."""
    X = np.vstack(inputs)
    pool_mean, pool_sd = X.mean(0), X.std(0)
    Z = [(x - pool_mean) / pool_sd for x in inputs]
    sums = [dict(n=len(z), s1=z.sum(0), S2=z.T @ z, sy=y.sum(0), Szy=z.T @ y) for z, y in zip(Z, strain)]
    return StaticsModel(inputs=Z, sums=sums, pool_sd=pool_sd)
