"""PATU655Stress runs: one CSV per run, read in sorted filename order (run index = position)."""
import os
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.ndimage import label, median_filter
from scipy.signal import butter, filtfilt

SAMPLE_RATE = 57.7  # Hz, one rate for all runs; the runs' time stamps give 56.9-58.7 Hz

# Gauges 1, 4, 5 sit on the lift boom and gauge 2 on the jib. Gauge 3 is at the noise floor and is
# used only as a common-mode witness for spikes.
GAUGES = ["Strain1LTL[ppm]", "Strain2TTop[ppm]", "Strain4LTRClose[ppm]", "Strain5LTRFar[ppm]"]
GAUGE_NAMES = ["g1", "g2", "g4", "g5"]
LIFT_GAUGES = [0, 2, 3]  # positions of gauges 1, 4, 5 in GAUGES
GAUGE3 = "Strain3LSide[ppm]"
PRESSURES = ["PA1[bar]", "PB1[bar]", "PA2[bar]", "PB2[bar]"]
INCLINOMETERS = ["Incl1[deg]", "Incl2[deg]"]
GYROS = ["LiftGyrZ[degps]", "JibGyrZ[degps]"]
VALVE_COMMANDS = ["Ulift[V]", "Ujib[V]"]
RUN6 = "070825-0930_TH1-17_TH2-90_dU-2_4"  # name of run 6, the only 2.4 V lift-valve step (180 kg)
INCLINOMETER_CUTOFF = 2.0  # Hz, the inclinometer low-pass of every reported result (boom_angle)

# Glitch rule per inclinometer: its boom's gyro, the departure from the gyro reference that marks a glitch (above the
# inclinometer's dynamic error, about 35 and 85 deg), and the departure of ordinary agreement (pooled 99th percentile).
# Each inclinometer reads its own boom's absolute angle (rate slope on its own gyro 1.09 and 0.99).
GLITCH_RULE = {"Incl1[deg]": ("LiftGyrZ[degps]", 45.0, 6.0), "Incl2[deg]": ("JibGyrZ[degps]", 90.0, 13.0)}
OFFSET_WINDOW = 115  # samples, 2 s
SPIKE = 30.0  # deg


@dataclass
class Run:
    name: str
    payload: int  # kg
    mode: str  # "step": lift-valve step program (TH1 in the name); "trajectory": free trajectory
    time_ns: np.ndarray  # the `Time[epoch_ms]` column actually holds epoch nanoseconds
    signals: dict

    @property
    def minutes(self):
        return (self.time_ns[-1] - self.time_ns[0]) / 1e9 / 60


def payload(name):
    """Payload in kg from names such as `..._M-180_pub.csv`, `..._M95_pub.csv` or `..._148kg_pub.csv`."""
    m = re.search(r"M-?(\d+)", name) or re.search(r"(\d+)kg", name)
    return int(m.group(1))


def supply_pressure(name):
    """Supply pressure in bar from the PS field of a name such as `..._PS-80_QS-80_...`."""
    return int(re.search(r"PS-?(\d+)", name).group(1))


def wrap(angle):
    return (angle + 180) % 360 - 180


def despike(inclinometer, gyro_rate, glitch_departure, agreement):
    """Unwrapped inclinometer angle with its glitches replaced by linear interpolation of the valid samples.

    The gyro measures how the boom turned; the inclinometer's absolute level and the slow disagreement of the two
    sensors (gyro bias, gain) form an offset that the 2-s median of their difference follows, also through a
    sustained level change. A sample is a glitch when it departs from this reference, gyro angle + offset, by more
    than the inclinometer's dynamic error ever does (glitch_departure), or sticks out from both neighbours by more than
    30 degrees, which neither the boom nor the 1.4-2.5 Hz dynamic error can do within one sample. A glitch extends over
    the contiguous samples that still depart by more than ordinary agreement. Below glitch_departure the
    inclinometer's dynamic error is kept: replacing it by the gyro would be gyro fusion, not despiking.
    """
    gyro_angle = np.cumsum(gyro_rate) / SAMPLE_RATE
    radians = np.deg2rad(inclinometer - gyro_angle)
    offset = np.degrees(np.arctan2(median_filter(np.sin(radians), OFFSET_WINDOW, mode="reflect"),
                                   median_filter(np.cos(radians), OFFSET_WINDOW, mode="reflect")))
    departure = wrap(inclinometer - gyro_angle - offset)

    step_in = wrap(departure[1:-1] - departure[:-2])
    step_out = wrap(departure[1:-1] - departure[2:])
    spike = np.r_[False, (np.sign(step_in) == np.sign(step_out))
                  & (np.minimum(np.abs(step_in), np.abs(step_out)) > SPIKE), False]
    seed = (np.abs(departure) > glitch_departure) | spike

    excursion, _ = label(np.abs(departure) > agreement)
    glitch = seed | np.isin(excursion, excursion[seed & (excursion > 0)])

    valid = np.flatnonzero(~glitch)
    return np.interp(np.arange(len(inclinometer)), valid, np.unwrap(inclinometer[valid], period=360))


def cutoff_label(cutoff):
    """The inclinometer cut-off as the result files write it: "2 Hz", or "none" for no low-pass."""
    return "none" if cutoff is None else f"{cutoff:g} Hz"


def inclinometer_lowpass(cutoff):
    """The inclinometer low-pass at `cutoff` Hz, a 2nd-order Butterworth, as (b, a)."""
    return butter(2, cutoff / (SAMPLE_RATE / 2), "low")


def boom_angle(inclinometer, gyro_rate, glitch_departure, agreement, cutoff=INCLINOMETER_CUTOFF):
    """Boom angle in degrees from an inclinometer record: despiked against the boom's gyro, zero-phase low-pass at
    `cutoff` Hz (2 Hz in every reported result; None leaves the despiked angle unfiltered), wrapped.

    The low-pass (2nd-order Butterworth, filtfilt) attenuates the inclinometer's dynamic error, which the despike
    leaves in place. Its cutoff sits above the gyro pose bandwidth (99.9 % of the gyro-integrated angle power lies below
    1.55 Hz), so the pose the gyros see passes. It does not remove the dynamic error: in the run with the largest valve
    step the inclinometer swings about three times the gyro-integrated angle, and most of the difference lies at
    1.4-2.5 Hz around that run's 1.6 Hz boom oscillation, where the filter still passes 71 % of the amplitude. Pose and
    error overlap there, so no cutoff separates them.

    The filtered angle is wrapped back to [-180, 180) degrees, the range of the record, for models that read degrees
    directly.
    """
    angle = despike(inclinometer, gyro_rate, glitch_departure, agreement)
    if cutoff is not None:
        angle = filtfilt(*inclinometer_lowpass(cutoff), angle)
    return wrap(angle)


def read_frames(path):
    """The record of one run with repeated DAQ frames removed.

    The logger repeats a frame when no new sample arrived; a row whose every signal equals the previous row is such a
    repeat and is dropped. This leaves about 57.7 samples per second, the rate the angle filter is designed for.
    """
    d = pd.read_csv(path).dropna()
    values = d.iloc[:, 1:].values
    new_frame = np.r_[True, np.any(values[1:] != values[:-1], axis=1)]
    return d[new_frame].reset_index(drop=True)


def read_run(path, cutoff=INCLINOMETER_CUTOFF):
    """One run (read_frames) with both inclinometers turned into boom angles (boom_angle, low-pass at `cutoff` Hz) with
    their own boom's gyro.

    Every consumer of the angles (statics model, sequence models) reads the filtered angles, in calibration and
    prediction alike.
    """
    d = read_frames(path)
    name = path.name
    signals = {c: d[c].values.astype(float) for c in d.columns[1:]}
    for c, (gyro, glitch_departure, agreement) in GLITCH_RULE.items():
        signals[c] = boom_angle(signals[c], signals[gyro], glitch_departure, agreement, cutoff)
    return Run(name=name, payload=payload(name), mode="step" if "TH1" in name else "trajectory",
               time_ns=d.iloc[:, 0].values.astype(np.int64), signals=signals)


def run_paths():
    """The run files of the dataset in $PATU655_DIR, in sorted name order."""
    return sorted((Path(os.environ["PATU655_DIR"]) / "raw").glob("*.csv"))
