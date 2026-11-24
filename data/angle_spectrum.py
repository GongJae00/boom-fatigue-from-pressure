"""The boom-angle spectrum from the gyros, against the 2 Hz inclinometer low-pass (data.runs.INCLINOMETER_CUTOFF).

pose bandwidth   Per boom, the frequencies below which 95, 99 and 99.9 % of the boom angle's power lies, the angle's
                 spectrum taken from its gyro rate: the rate's spectrum, averaged over 2048-sample Hann segments with
                 half overlap and summed over all runs, divided by (2 pi f)^2 above 0.05 Hz. No strain or damage
                 enters. The low-pass was first applied while examining the statics model's damage over-estimate on
                 run 6; this measure, taken afterwards without strain or damage, places 99.9 % of both booms' angle
                 power below its cutoff.
run 6 vibration  Per boom, the peak above 0.5 Hz of run 6's gyro-rate spectrum (same segments), the frequency at which
                 that run's boom oscillates, and the share of the amplitude the low-pass keeps there: |H(f)|^2, squared
                 because filtfilt runs the filter twice.
"""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.signal import freqz

from data.runs import GYROS, INCLINOMETER_CUTOFF, SAMPLE_RATE, inclinometer_lowpass
from data.study import WORKERS, load_study

RESULTS = Path(__file__).resolve().parents[1] / "results" / "data"
SEGMENT = 2048  # samples per Hann segment of the gyro-rate spectrum
ANGLE_FLOOR = 0.05  # Hz, lowest frequency at which the rate spectrum is turned into an angle spectrum
POWER_SHARES = {"frequency_95": 0.95, "frequency_99": 0.99, "frequency_999": 0.999}
VIBRATION_FLOOR = 0.5  # Hz, above the slow boom motion the valve steps command, below the boom mode


def rate_spectrum(rate):
    """Power spectrum of a gyro rate, averaged over Hann segments with half overlap; zero for a run shorter than one."""
    rate = rate - rate.mean()
    segments = [rate[i:i + SEGMENT] * np.hanning(SEGMENT) for i in range(0, len(rate) - SEGMENT + 1, SEGMENT // 2)]
    return np.mean([np.abs(np.fft.rfft(s)) ** 2 for s in segments], 0) if segments else 0


def pose_bandwidth(runs):
    f = np.fft.rfftfreq(SEGMENT, 1 / SAMPLE_RATE)
    above = f > ANGLE_FLOOR
    rows = []
    for boom, gyro in zip(("lift boom", "jib"), GYROS):
        rate_power = sum(rate_spectrum(np.asarray(r.signals[gyro], float)) for r in runs)
        angle_power = rate_power[above] / (2 * np.pi * f[above]) ** 2
        cumulative_share = np.cumsum(angle_power) / angle_power.sum()
        rows.append(dict(boom=boom, gyro=gyro, **{name: f[above][np.searchsorted(cumulative_share, share)]
                                                  for name, share in POWER_SHARES.items()}))
    return pd.DataFrame(rows)


def run6_vibration(run):
    f = np.fft.rfftfreq(SEGMENT, 1 / SAMPLE_RATE)
    above = f > VIBRATION_FLOOR
    rows = []
    for boom, gyro in zip(("lift boom", "jib"), GYROS):
        peak = f[above][np.argmax(rate_spectrum(np.asarray(run.signals[gyro], float))[above])]
        _, response = freqz(*inclinometer_lowpass(INCLINOMETER_CUTOFF), worN=[peak], fs=SAMPLE_RATE)
        rows.append(dict(boom=boom, gyro=gyro, frequency=peak, amplitude_passed=np.abs(response[0]) ** 2))
    return pd.DataFrame(rows)


def main():
    study = load_study(WORKERS)
    bandwidth = pose_bandwidth(study.runs)
    bandwidth.to_csv(RESULTS / "pose_bandwidth.csv", index=False)
    print(bandwidth.round(3).to_string(index=False))
    vibration = run6_vibration(study.runs[study.run6])
    vibration.to_csv(RESULTS / "run6_vibration.csv", index=False)
    print(vibration.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
