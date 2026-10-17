"""Statics lines: the two premises of the statics model checked in the data up to 278 kg. At a fixed pose the net lift
force is linear in the payload mass, and the gauge strain is linear in that force.

Quasi-static samples (both boom gyro rates, low-passed at 1 Hz, below 1 deg/s for +-1 s) are grouped by pose bin
(data.crane.pose_bin) and payload; a bin enters when 95, 180 and 278 kg each hold at least MIN_SAMPLES quasi-static
samples in it. On the bin medians of the lighter payloads, force = a + b mass and strain = c + d force are fitted and
evaluated at 278 kg; the relative error is (prediction - measured) / measured, per bin.
"""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.ndimage import maximum_filter1d
from scipy.signal import butter, filtfilt

from data.crane import lift_force, pose_bin
from data.runs import GAUGE_NAMES, SAMPLE_RATE
from data.study import WORKERS, load_study

RESULTS = Path(__file__).resolve().parents[1] / "results" / "statics"
MIN_SAMPLES = 58  # samples per payload and pose bin, about 1 s
GYRO_LOWPASS = butter(2, 1 / (SAMPLE_RATE / 2), "low")
STILL_RATE, STILL_HOLD = 1.0, 1.0  # deg/s, s


def quasi_static(signals):
    """[n] bool: both boom gyro rates, low-passed at 1 Hz (the raw rates carry about 2 deg/s rms noise), stay below
    STILL_RATE for +-STILL_HOLD."""
    motion = np.maximum(np.abs(filtfilt(*GYRO_LOWPASS, signals["LiftGyrZ[degps]"])),
                        np.abs(filtfilt(*GYRO_LOWPASS, signals["JibGyrZ[degps]"])))
    return maximum_filter1d(motion, 2 * int(STILL_HOLD * SAMPLE_RATE) + 1) < STILL_RATE


def statics_lines(runs, strain):
    """One row per pose bin with 95, 180 and 278 kg (module docstring): the 278 kg force and strain, and the relative
    errors of the lines fitted on the lighter payloads."""
    frames = []
    for run, x in zip(runs, strain):
        still = quasi_static(run.signals)
        frame = pd.DataFrame({"payload": run.payload, "bin": pose_bin(run.signals), "force": lift_force(run.signals),
                              **{g: x[:, k] for k, g in enumerate(GAUGE_NAMES)}})
        frames.append(frame[still])
    medians = pd.concat(frames).groupby(["bin", "payload"]).agg(samples=("force", "size"), force=("force", "median"),
                                                                **{g: (g, "median") for g in GAUGE_NAMES})
    medians = medians[medians.samples >= MIN_SAMPLES].reset_index()

    rows = []
    for b, m in medians.groupby("bin"):
        if not {95, 180, 278} <= set(m.payload):
            continue
        light, heavy = m[m.payload != 278], m[m.payload == 278].iloc[0]
        row = dict(bin=b, payloads_fitted=len(light), force_278=heavy.force,
                   force_error=np.polyval(np.polyfit(light.payload, light.force, 1), 278) / heavy.force - 1)
        for g in GAUGE_NAMES:
            row[f"strain_278_{g}"] = heavy[g]
            row[f"strain_error_{g}"] = np.polyval(np.polyfit(light.force, light[g], 1), heavy.force) / heavy[g] - 1
        rows.append(row)
    return pd.DataFrame(rows)


def main():
    study = load_study(WORKERS)
    lines = statics_lines(study.runs, study.strain)
    lines.to_csv(RESULTS / "statics_lines.csv", index=False)
    print(f"{len(lines)} pose bins; median relative error at 278 kg:",
          lines.filter(like="error").median().round(4).to_dict())


if __name__ == "__main__":
    main()
