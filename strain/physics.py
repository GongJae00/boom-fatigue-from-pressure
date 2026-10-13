"""The crane's statics and first boom mode in the data: the check of the statics relation and the reason for the two
cutoffs.

Geometry: the pins of the published PATU 655 crane (Khadim's Exudyn model of this crane,
github.com/qkhadim22/SLIDE-EstimatingStructuralDeflection @974f0fd, container.py), which Fig. 1 draws, and the
lift-cylinder areas that turn the two lift chamber pressures into the net lift force (bore 100 mm, rod 56 mm: Komarov,
Zhidchenko and Handroos, SICFP'25, Table 1). World frame at joint 1 (J1):
x horizontal outward, y up. Lift-boom points are in the lift frame (origin J1, x along the boom), jib points in the
tilt frame (origin J2, x toward the tip).

statics lines   At a fixed pose, statics makes the net lift force linear in the payload mass and the gauge strain
                linear in that force. Quasi-static samples (both boom gyro rates, low-passed at 1 Hz, below
                1 deg/s for +-1 s) are grouped by pose bin (pose_bin) and payload; a bin enters when 95, 180 and
                278 kg each hold at least MIN_SAMPLES quasi-static samples in it. On the bin medians of the lighter
                payloads, force = a + b mass and strain = c + d force are fitted and evaluated at 278 kg; the relative
                error is (prediction - measured) / measured, per bin. The text reports the median over bins.
boom mode       After every lift-valve step of the step runs, the largest 1-4 Hz periodogram peak of the gauge-5 strain
                over 0.3-3.3 s, kept when it holds over 0.3 of the 0.5-6 Hz power and the strain moves more than
                20 ppm peak to peak. Steps at lift angles of 10-40 deg, grouped by jib program (the jib angle relative
                to the lift boom: folded, middle, extended) and payload; the median frequency per group. The folded
                jib's medians sit near the 4 Hz edge of the search band.
pose bandwidth  Per boom, the frequencies below which 95, 99 and 99.9 % of the boom angle's power lies, the angle's
                spectrum taken from its gyro rate: the rate's spectrum, averaged over 2048-sample Hann segments with
                half overlap and summed over all runs, divided by (2 pi f)^2 above 0.05 Hz. No strain or damage
                enters. The inclinometer low-pass (data/runs.py, 2 Hz) was first applied while examining the statics
                model's damage over-estimate on run 6; this measure, which uses no strain or damage, places 99.9 % of
                both booms' angle power below it.
run 6 vibration Per boom, the peak above 0.5 Hz of run 6's gyro-rate spectrum (same segments as above), the frequency
                at which that run's boom oscillates, and the share of the amplitude the inclinometer low-pass keeps
                there: |H(f)|^2 of data.runs.INCLINOMETER_LOWPASS, squared because filtfilt runs the filter twice.

Run as `python -m strain.physics`; writes results/strain/statics_lines.csv (one row per pose bin),
results/strain/boom_mode.csv (one row per jib program and payload), results/strain/pose_bandwidth.csv and
results/strain/run6_vibration.csv (one row per boom each).
"""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.ndimage import maximum_filter1d
from scipy.signal import butter, detrend, filtfilt, freqz

from data.runs import GAUGE_NAMES, GYROS, INCLINOMETER_LOWPASS, RUN6, SAMPLE_RATE, wrap
from data.study import WORKERS, load_study

RESULTS = Path(__file__).resolve().parents[1] / "results" / "strain"

LIFT_AREAS = (np.pi / 4 * 0.100 ** 2, np.pi / 4 * (0.100 ** 2 - 0.056 ** 2))  # piston, rod side; 100/56 mm
INCL1_OFFSET = 0.30  # deg: Incl1 follows the J1-J2 line, 0.30 deg above the lift-frame x axis
PILLAR_PIN = np.array([0.260, -1.039987])  # lift-cylinder base relative to J1 (pillar, fixed)
LIFT_ROD_PIN = np.array([0.30419, -0.10001])  # lift frame
J2 = np.array([2.885, 0.01515])  # lift frame
TIP = np.array([2.035, 0.337])  # tilt frame, payload attachment on the extension boom
JIB_SECTION = np.array([0.405, 0.266])  # tilt frame, the jib gauge section, 500 mm below J3

LIFT_EDGES = np.arange(-15, 91, 5.0)  # deg, lift angle
JIB_EDGES = np.arange(-180, 1, 10.0)  # deg, jib angle relative to the lift boom
MIN_SAMPLES = 58  # samples per payload and pose bin, about 1 s
GYRO_LOWPASS = butter(2, 1 / (SAMPLE_RATE / 2), "low")
STILL_RATE, STILL_HOLD = 1.0, 1.0  # deg/s, s

STEP = 0.3  # V, smallest change of the lift-valve command counted as a step
MODE_WINDOW = (0.3, 3.3)  # s after the step
MODE_BAND, POWER_BAND = (1.0, 4.0), (0.5, 6.0)  # Hz
CLEAR_SHARE, CLEAR_RANGE = 0.3, 20.0  # share of the 0.5-6 Hz power, strain peak to peak (ppm)
MATCHED_LIFT = (10.0, 40.0)  # deg, lift angle at the step
JIB_PROGRAMS = ([-180, -120, -80, 0], ["folded", "middle", "extended"])  # deg, relative jib angle at the step
MODE_GAUGE = GAUGE_NAMES.index("g5")

SEGMENT = 2048  # samples per Hann segment of the gyro-rate spectrum
ANGLE_FLOOR = 0.05  # Hz, lowest frequency at which the rate spectrum is turned into an angle spectrum
POWER_SHARES = {"frequency_95": 0.95, "frequency_99": 0.99, "frequency_999": 0.999}
VIBRATION_FLOOR = 0.5  # Hz, above the slow boom motion the valve steps command, below the boom mode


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


def dominant_frequency(x):
    """(Frequency in Hz of the largest MODE_BAND periodogram peak of a detrended, Hann-windowed window, zero padded to
    0.01 Hz; the share of the POWER_BAND power within 0.25 Hz of it)."""
    x = detrend(x) * np.hanning(len(x))
    n = int(SAMPLE_RATE / 0.01)
    power = np.abs(np.fft.rfft(x, n)) ** 2
    f = np.fft.rfftfreq(n, 1 / SAMPLE_RATE)
    band = (f >= MODE_BAND[0]) & (f <= MODE_BAND[1])
    k = np.flatnonzero(band)[np.argmax(power[band])]
    wide = (f >= POWER_BAND[0]) & (f <= POWER_BAND[1])
    return f[k], power[(f > f[k] - 0.25) & (f < f[k] + 0.25)].sum() / power[wide].sum()


def boom_mode(runs, strain):
    """One row per jib program and payload: the step events with a clear peak and their median frequency (module
    docstring)."""
    a, b = int(MODE_WINDOW[0] * SAMPLE_RATE), int(MODE_WINDOW[1] * SAMPLE_RATE)
    rows = []
    for run, x in zip(runs, strain):
        if run.mode != "step":
            continue
        u = run.signals["Ulift[V]"]
        for t in np.flatnonzero(np.abs(np.diff(u)) > STEP) + 1:
            if t + b >= len(u) or np.any(np.abs(np.diff(u[t:t + b])) > STEP):  # the next step falls in the window
                continue
            window = x[t + a:t + b, MODE_GAUGE]
            frequency, share = dominant_frequency(window)
            rows.append(dict(payload=run.payload, lift=run.signals["Incl1[deg]"][t],
                             jib=wrap(run.signals["Incl2[deg]"][t] - run.signals["Incl1[deg]"][t]),
                             frequency=frequency, share=share, strain_range=np.ptp(window)))
    events = pd.DataFrame(rows)
    clear = events[(events.share > CLEAR_SHARE) & (events.strain_range > CLEAR_RANGE)
                   & (events.lift > MATCHED_LIFT[0]) & (events.lift <= MATCHED_LIFT[1])]
    program = pd.cut(clear.jib, JIB_PROGRAMS[0], labels=JIB_PROGRAMS[1])
    return (clear.groupby([program, "payload"], observed=True).frequency.agg(events="size", frequency="median")
            .reset_index(names=["jib_program", "payload"]))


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


def run6_vibration(runs):
    run = next(r for r in runs if RUN6 in r.name)
    f = np.fft.rfftfreq(SEGMENT, 1 / SAMPLE_RATE)
    above = f > VIBRATION_FLOOR
    rows = []
    for boom, gyro in zip(("lift boom", "jib"), GYROS):
        peak = f[above][np.argmax(rate_spectrum(np.asarray(run.signals[gyro], float))[above])]
        _, response = freqz(*INCLINOMETER_LOWPASS, worN=[peak], fs=SAMPLE_RATE)
        rows.append(dict(boom=boom, gyro=gyro, frequency=peak, amplitude_passed=np.abs(response[0]) ** 2))
    return pd.DataFrame(rows)


def main():
    study = load_study(WORKERS)
    lines = statics_lines(study.runs, study.strain)
    lines.to_csv(RESULTS / "statics_lines.csv", index=False)
    print(f"{len(lines)} pose bins; median relative error at 278 kg:",
          lines.filter(like="error").median().round(4).to_dict())
    mode = boom_mode(study.runs, study.strain)
    mode.to_csv(RESULTS / "boom_mode.csv", index=False)
    print(mode.round(2).to_string(index=False))
    bandwidth = pose_bandwidth(study.runs)
    bandwidth.to_csv(RESULTS / "pose_bandwidth.csv", index=False)
    print(bandwidth.round(3).to_string(index=False))
    vibration = run6_vibration(study.runs)
    vibration.to_csv(RESULTS / "run6_vibration.csv", index=False)
    print(vibration.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
