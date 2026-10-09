"""Inputs of the strain map: chamber pressures and boom angles.

The reported map uses the static-beam basis: each chamber pressure times a pose basis in the two
inclinometer angles, plus gravity terms. In a static boom the bending moment at a gauge is a cylinder
force times a pose-dependent lever arm plus self-weight, and the unknown lever arms are expanded in
cos/sin of the boom angles. No payload or strain input is used.
"""
import numpy as np

from data.runs import INCLINOMETERS, PRESSURES


def pose_basis(signals):
    """[1, cos t1, sin t1, cos t2, sin t2, cos(t2 - t1), sin(t2 - t1)] of the two inclinometer angles."""
    t1, t2 = (np.deg2rad(signals[c]) for c in INCLINOMETERS)
    return np.c_[np.ones_like(t1), np.cos(t1), np.sin(t1), np.cos(t2), np.sin(t2), np.cos(t2 - t1), np.sin(t2 - t1)]


def pressure_pose(signals, pressure_channels):
    """Each pressure times each pose term, then the six non-constant pose terms (gravity)."""
    pose = pose_basis(signals)
    P = np.c_[[signals[c] for c in pressure_channels]].T
    return np.c_[(P[:, :, None] * pose[:, None, :]).reshape(len(pose), -1), pose[:, 1:]]


# The reported map (34 columns) and, for strain/sensors.py, the same four pressures without the boom angles.
SENSOR_SETS = {
    "pressures": lambda s: np.c_[[s[c] for c in PRESSURES]].T,
    "pressures_pose": lambda s: pressure_pose(s, PRESSURES),
}


def map_inputs(runs, sensor_set):
    """Per run, the input columns [n_i, p] of one sensor set."""
    return [SENSOR_SETS[sensor_set](r.signals) for r in runs]
