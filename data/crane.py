"""The test crane: the pin geometry the overview figure draws, the net lift-cylinder force, and the pose bins in which
samples of different payloads are compared at the same pose.

Geometry: the pins of the published PATU 655 crane (Khadim's Exudyn model of this crane,
github.com/qkhadim22/SLIDE-EstimatingStructuralDeflection @974f0fd, container.py) and the lift-cylinder areas that
turn the two lift chamber pressures into the net lift force (bore 100 mm, rod 56 mm: Komarov, Zhidchenko and Handroos,
SICFP'25, Table 1). World frame at joint 1 (J1): x horizontal outward, y up. Lift-boom points are in the lift frame
(origin J1, x along the boom), jib points in the tilt frame (origin J2, x toward the tip).
"""
import numpy as np

from data.runs import wrap

LIFT_AREAS = (np.pi / 4 * 0.100 ** 2, np.pi / 4 * (0.100 ** 2 - 0.056 ** 2))  # piston, rod side; 100/56 mm
INCL1_OFFSET = 0.30  # deg: Incl1 follows the J1-J2 line, 0.30 deg above the lift-frame x axis
PILLAR_PIN = np.array([0.260, -1.039987])  # lift-cylinder base relative to J1 (pillar, fixed)
LIFT_ROD_PIN = np.array([0.30419, -0.10001])  # lift frame
J2 = np.array([2.885, 0.01515])  # lift frame
TIP = np.array([2.035, 0.337])  # tilt frame, payload attachment on the extension boom
JIB_SECTION = np.array([0.405, 0.266])  # tilt frame, the jib gauge section, 500 mm below J3

LIFT_EDGES = np.arange(-15, 91, 5.0)  # deg, lift angle
JIB_EDGES = np.arange(-180, 1, 10.0)  # deg, jib angle relative to the lift boom


def rotate(angle, p):
    """Point p [2] rotated by angle [n] (rad) -> [n, 2]."""
    c, s = np.cos(angle), np.sin(angle)
    return np.c_[c * p[0] - s * p[1], s * p[0] + c * p[1]]


def lift_force(signals):
    """Net lift-cylinder force [n] in N, piston side minus rod side: PA1 A_piston - PB1 A_rod."""
    return (signals["PA1[bar]"] * LIFT_AREAS[0] - signals["PB1[bar]"] * LIFT_AREAS[1]) * 1e5


def pose_bin(signals):
    """Index [n] of the (lift angle, relative jib angle) bin of each sample, 5 x 10 degrees."""
    lift = np.digitize(signals["Incl1[deg]"], LIFT_EDGES)
    jib = np.digitize(wrap(signals["Incl2[deg]"] - signals["Incl1[deg]"]), JIB_EDGES)
    return np.ravel_multi_index((lift, jib), (len(LIFT_EDGES) + 1, len(JIB_EDGES) + 1))
