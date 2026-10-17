import numpy as np

from data.reference import candidates, reference_strain, rolling_median
from data.runs import GAUGE3, GAUGES, GYROS, PRESSURES, SAMPLE_RATE, VALVE_COMMANDS

N = int(60 * SAMPLE_RATE)


def quiet_run(seed=0, moving=False):
    """Every channel the rule reads: 1 ppm / 1 bar noise; valves at neutral, or stepping every second."""
    rng = np.random.default_rng(seed)
    signals = {c: rng.normal(0, 1, N) for c in GAUGES + [GAUGE3] + PRESSURES + GYROS}
    signals[VALVE_COMMANDS[0]] = np.full(N, 5.8)
    signals[VALVE_COMMANDS[1]] = np.full(N, 6.0)
    if moving:
        signals[VALVE_COMMANDS[0]] = 5.8 - 0.6 * ((np.arange(N) // int(SAMPLE_RATE)) % 2)
    return signals


def test_clean_2hz_sine_is_left_untouched():
    """The candidate threshold alone flags about half of a smooth 2 Hz oscillation, so a despiker built on it would
    clip real peaks; the width gate of the reference rule keeps all of it, even with every sample at rest."""
    signals = quiet_run()
    t = np.arange(N) / SAMPLE_RATE
    sine = 100 * np.sin(2 * np.pi * 2.0 * t)
    signals[GAUGES[0]] = sine.copy()
    assert abs(candidates(sine - rolling_median(sine)).mean() - 0.478) < 0.01
    assert np.array_equal(reference_strain(signals)[:, 0], sine)


def test_spike_removed_only_when_common_mode_or_at_rest():
    t = 1000
    moving = quiet_run(moving=True)
    for c in (GAUGES[0], GAUGE3, GAUGES[1]):
        moving[c][t] += 60.0  # one-sample spike on gauge 1, gauge 3 and the other boom (gauge 2)
    out = reference_strain(moving)
    assert abs(out[t, 0]) < 5 and abs(out[t, 1]) < 5

    local = quiet_run(moving=True)
    local[GAUGES[0]][t] += 60.0  # gauge 1 only, during motion: kept
    assert reference_strain(local)[t, 0] == local[GAUGES[0]][t]

    rest = quiet_run()
    rest[GAUGES[0]][t] += 60.0  # gauge 1 only, valves at rest: removed
    assert abs(reference_strain(rest)[t, 0]) < 5


def test_reference_changes_few_samples(study):
    changed = np.mean([np.mean(s != np.c_[[r.signals[g] for g in GAUGES]].T) for s, r in zip(study.strain, study.runs)])
    assert abs(changed - 0.0134) < 0.001
