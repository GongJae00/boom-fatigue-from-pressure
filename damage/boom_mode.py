"""The first boom mode in the strain, the reason for the two damage cutoffs: fc = 5 Hz passes most of the boom's
vibration into the damage and fc = 2 Hz only part of it.

After every lift-valve step of the step runs, the largest 1-4 Hz periodogram peak of the gauge-5 strain over 0.3-3.3 s,
kept when it holds over 0.3 of the 0.5-6 Hz power and the strain moves more than 20 ppm peak to peak. Steps at lift
angles of 10-40 deg, grouped by jib program (the jib angle relative to the lift boom: folded, middle, extended) and
payload; the median frequency per group. The folded jib's medians sit near the 4 Hz edge of the search band.
"""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.signal import detrend

from data.runs import GAUGE_NAMES, SAMPLE_RATE, wrap
from data.study import WORKERS, load_study

RESULTS = Path(__file__).resolve().parents[1] / "results" / "damage"
STEP = 0.3  # V, smallest change of the lift-valve command counted as a step
MODE_WINDOW = (0.3, 3.3)  # s after the step
MODE_BAND, POWER_BAND = (1.0, 4.0), (0.5, 6.0)  # Hz
CLEAR_SHARE, CLEAR_RANGE = 0.3, 20.0  # share of the 0.5-6 Hz power, strain peak to peak (ppm)
MATCHED_LIFT = (10.0, 40.0)  # deg, lift angle at the step
JIB_PROGRAMS = ([-180, -120, -80, 0], ["folded", "middle", "extended"])  # deg, relative jib angle at the step
MODE_GAUGE = GAUGE_NAMES.index("g5")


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


def main():
    study = load_study(WORKERS)
    mode = boom_mode(study.runs, study.strain)
    mode.to_csv(RESULTS / "boom_mode.csv", index=False)
    print(mode.round(2).to_string(index=False))


if __name__ == "__main__":
    main()
