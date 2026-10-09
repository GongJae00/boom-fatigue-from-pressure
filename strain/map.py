"""Linear strain map, one ridge model per gauge, fitted from per-run summed statistics.

Inputs are standardized once with the mean and std of all 108 runs (Z). Pressures and angles need no
gauge, so this pool scaling is available at deployment. A fit on a calibration set of runs uses only the
sums n, sum z, sum z z^T, sum y and sum z y^T of those runs, so thousands of calibration draws reuse one
pass over the data.

The statics model (the code's M0) standardizes with the calibration set's own std (+1e-9 on the raw scale) and
fits a ridge with alpha = 1e-3, identical to sklearn's Ridge on StandardScaler output with an unpenalized intercept.
"""
from dataclasses import dataclass

import numpy as np

ALPHA = 1e-3


@dataclass
class Design:
    Z: list  # pool-standardized inputs per run, [n_i, p]
    sums: list  # per run: n, s1 = sum z, S2 = sum z z^T, sy = sum y, Szy = sum z y^T
    pool_sd: np.ndarray  # raw-scale std of each input column over all runs


def make_design(inputs, targets):
    """inputs: per run [n_i, p]; targets: per run [n_i, gauges] strain the map is fitted to."""
    X = np.vstack(inputs)
    pool_mean, pool_sd = X.mean(0), X.std(0)
    Z = [(x - pool_mean) / pool_sd for x in inputs]
    sums = [dict(n=len(z), s1=z.sum(0), S2=z.T @ z, sy=y.sum(0), Szy=z.T @ y) for z, y in zip(Z, targets)]
    return Design(Z=Z, sums=sums, pool_sd=pool_sd)


def fit(design, calibration_runs):
    """(beta [p, gauges], intercept [gauges]) acting on pool-standardized inputs."""
    runs = [design.sums[i] for i in calibration_runs]
    n = sum(r["n"] for r in runs)
    s1 = sum(r["s1"] for r in runs)
    S2 = sum(r["S2"] for r in runs)
    sy = sum(r["sy"] for r in runs)
    Szy = sum(r["Szy"] for r in runs)
    z_mean, y_mean = s1 / n, sy / n
    C = S2 - n * np.outer(z_mean, z_mean)
    c_zy = Szy - n * np.outer(z_mean, y_mean)

    scale = np.sqrt(np.clip(np.diag(C) / n, 0, None)) + 1e-9 / design.pool_sd
    A = C / np.outer(scale, scale) + ALPHA * np.eye(len(z_mean))
    beta = np.linalg.solve(A, c_zy / scale[:, None]) / scale[:, None]
    return beta, y_mean - z_mean @ beta


def predict(design, run, fitted):
    beta, intercept = fitted
    return design.Z[run] @ beta + intercept


def calibrate(design, calibration_runs):
    """The map fitted on the calibration runs, as a function run -> predicted strain."""
    fitted = fit(design, calibration_runs)
    return lambda i: predict(design, i, fitted)


def r2(strain, prediction):
    """Strain R^2 per gauge of one run, 1 - SSE / SST with SST about the run's own mean."""
    return 1 - np.sum((strain - prediction) ** 2, axis=0) / np.sum((strain - strain.mean(0)) ** 2, axis=0)
