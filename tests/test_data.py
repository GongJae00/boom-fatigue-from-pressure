import collections

import numpy as np

import pytest

from data.runs import GLITCH_RULE, SAMPLE_RATE, boom_angle, despike, payload, wrap


def test_payload_from_regular_and_irregular_names():
    assert payload("060825-1458_TH1-17_TH2-90_dU-0_6_dT-0_5_PS-80_QS-80_M-180_pub.csv") == 180
    assert payload("TH1-17_TH2-90_dU-1_2_dT-1_0_PS-90_QS-80_M-180-up_down-const6_3_pub.csv") == 180
    assert payload("S1_Ulift-0.38_0.43_0.58_0.63_0.65_0.70_Ujib-0.38_0.40_0.45_0.58_0.78_PS100_M95_pub.csv") == 95
    assert payload("09h50m_RemPATU__Ulift-0.715_0.709_0.701_0.380_0.394_Ujib-0.780_0.772_0.380_0.390_0.396"
                   "_QS100_PS100_148kg_pub.csv") == 148


def test_run_and_payload_counts(study):
    assert len(study.runs) == 108
    assert collections.Counter(study.payload.tolist()) == {95: 29, 180: 44, 278: 33, 148: 2}
    assert collections.Counter(study.mode.tolist()) == {"step": 99, "trajectory": 9}


def test_repeated_frames_removed(study):
    samples = sum(len(r.time_ns) for r in study.runs)
    hours = study.minutes.sum() / 60
    assert samples == 1_787_209
    assert abs(hours - 8.60) < 0.005
    assert abs(samples / (hours * 3600) - 57.7) < 0.05
    for r in study.runs:
        values = np.c_[[r.signals[c] for c in r.signals]].T
        assert np.all(np.any(values[1:] != values[:-1], axis=1))


@pytest.mark.parametrize("channel", list(GLITCH_RULE))
def test_glitches_of_one_and_six_samples_are_removed(channel):
    """With a still boom, a one-sample glitch of 60 degrees (below Incl2's glitch departure, caught as a spike) and a
    six-sample burst of 120 degrees are replaced by the level around them."""
    _, glitch_departure, agreement = GLITCH_RULE[channel]
    level = np.full(400, -30.0)
    for start, length, size in ((200, 1, 60.0), (200, 6, 120.0)):
        x = level.copy()
        x[start:start + length] += size
        assert np.allclose(despike(x, np.zeros(400), glitch_departure, agreement), level)


@pytest.mark.parametrize("channel", list(GLITCH_RULE))
def test_sustained_level_change_is_followed_not_frozen(channel):
    """Lock test: -40 deg, a ramp of 20-deg steps, then -90 deg held, with a silent gyro. The despiked angle takes the
    new level from its first sample on."""
    _, glitch_departure, agreement = GLITCH_RULE[channel]
    x = np.r_[np.full(100, -40.0), -40 + 20 * np.arange(1, 4), np.full(300, -90.0)]
    assert np.array_equal(despike(x, np.zeros(len(x)), glitch_departure, agreement)[103:], np.full(300, -90.0))


@pytest.mark.parametrize("channel", list(GLITCH_RULE))
def test_swing_the_gyro_confirms_is_kept(channel):
    """A 40-deg swing in 1 s with a decaying 1.6 Hz oscillation, read by the inclinometer with a lag error of 0.45 s x
    rate and 1-deg noise and by a gyro with the record's gain and bias mismatch: no sample is edited."""
    _, glitch_departure, agreement = GLITCH_RULE[channel]
    t = np.arange(int(20 * SAMPLE_RATE)) / SAMPLE_RATE
    s = np.clip(t - 8, 0, 1)
    angle = -30 + 40 * (3 * s ** 2 - 2 * s ** 3) + 4 * np.sin(2 * np.pi * 1.6 * (t - 9)) * np.exp(-(t - 9) / 2) * (t > 9)
    rate = np.gradient(angle, 1 / SAMPLE_RATE)
    x = angle - 0.45 * rate + np.random.default_rng(6).normal(0, 1, len(t))
    assert np.array_equal(despike(x, (rate - 0.37) / 1.09, glitch_departure, agreement), x)


@pytest.mark.parametrize("channel", list(GLITCH_RULE))
def test_wrap_through_180_is_preserved(channel):
    """A ramp from 170 to 210 deg, recorded wrapped, with the matching gyro rate: the despiked angle is the unwrapped
    ramp and the boom angle moves by less than 1 deg per sample."""
    _, glitch_departure, agreement = GLITCH_RULE[channel]
    ramp = 170 + 0.1 * np.arange(400)
    rate = np.full(400, 0.1 * SAMPLE_RATE)
    assert np.allclose(despike(wrap(ramp), rate, glitch_departure, agreement), ramp)
    assert np.abs(wrap(np.diff(boom_angle(wrap(ramp), rate, glitch_departure, agreement)))).max() < 1


def test_run67_burst_is_removed(study):
    """Run 67 (110825-1600) holds a six-sample Incl2 burst at 12844-12849 whose first jump exceeds 180 deg; a
    3-sample median turns it into a full turn (334 deg in one sample). With the gyro despike its boom angle moves
    less than 30 deg per sample (at most 4.9 deg)."""
    run = study.runs[67]
    assert run.name.startswith("110825-1600")
    assert np.abs(wrap(np.diff(run.signals["Incl2[deg]"]))).max() < 30
