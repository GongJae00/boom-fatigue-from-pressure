"""The reported numbers, recomputed from the raw data to the precision each docstring states."""
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from damage.boom_mode import boom_mode
from damage.miner import CELLS, damage_table
from damage.ratio import ratio
from damage.share import cycles_beyond_training, damage_share_table
from data.angle_spectrum import pose_bandwidth, run6_vibration
from data.draws import budget_draws, fresh_spread_draws, twenty_run_draws
from data.force_ratio import same_pose_envelope, same_pose_force_ratio
from data.runs import LIFT_GAUGES
from data.study import WORKERS
from sequence.composition import coverage_table
from statics.calibration import calibrated_damage, converged
from statics.cutoff import ANGLE_CUTOFFS, cutoff_rows
from statics.fresh_draws import DRAWS, pass_rate
from statics.lines import statics_lines
from statics.model import statics_model
from statics.sensors import SENSOR_SETS
from statics.validation import (gauge_ratio_table, held_out_strain, payload_ratio_table, per_run_ratio_table,
                                ratio_table, without_largest_runs_table)


def test_held_out_payload_ratio(study, statics, measured):
    """results/statics/ratio.csv, held-out payload, over step and trajectory runs at fc 2 and 5 Hz and m = 3 and 5: all
    four gauges within 0.9201-1.0529. results/statics/ratio_payload.csv, over all runs of each payload: within 0.8359
    (180 kg) - 1.3272 (148 kg). results/statics/ratio_without_largest_runs.csv: the two 278 kg runs at 100 bar carry
    0.6726 of the step-run damage at fc 5 Hz, m = 5; without them the step-run ratio spans 0.8774-0.9326 and the
    278 kg ratio 0.9012-0.9494. results/statics/ratio_gauge.csv: each lift-boom gauge (1, 4, 5) within 0.9086-1.0650
    over the eight cells and the jib gauge 2 within 0.8209-1.3246, the lift-boom gauges carrying 0.9754-0.9975 of the
    measured damage. results/damage/damage_share.csv at fc 5 Hz, m = 5: the two largest step runs carry 0.8471 and
    the 13 step runs at 100 bar or more 0.9073 of the 278 kg measured damage, run 6 carries 0.2074 of the 180 kg
    measured damage, and at fc 5 Hz, m = 3 the two largest step runs carry 0.5333. results/statics/ratio_per_run.csv:
    the ratio of each run on its own has medians 0.9364, 0.8822, 0.8750, 0.8571 and 71.3, 43.5, 80.6, 59.3 % of runs
    within +-20 % at (fc, m) = (2, 3), (2, 5), (5, 3), (5, 5)."""
    with get_context("fork").Pool(WORKERS) as pool:
        D_pred = np.array(pool.map(damage_table, held_out_strain(statics, study.payload)))
    r = pd.DataFrame(ratio_table(D_pred, measured, study.mode)).ratio
    assert np.allclose([r.min(), r.max()], [0.9201, 1.0529], rtol=0, atol=5e-5)

    per_payload = pd.DataFrame(payload_ratio_table(D_pred, measured, study.payload))
    r = per_payload.set_index("payload").ratio
    assert np.allclose([r.min(), r.max()], [0.8359, 1.3272], rtol=0, atol=5e-5)
    assert (r.idxmin(), r.idxmax()) == (180, 148)

    names = [run.name for run in study.runs]
    without = pd.DataFrame(without_largest_runs_table(D_pred, measured, study.mode, study.payload, names))
    assert all("TH1-0-45" in name and "PS-100" in name and "M-278" in name for name in without.left_out[0].split())
    share = without.set_index(["runs", "fc", "m"]).left_out_share
    assert np.isclose(share["step", 5, 5], 0.6726, rtol=0, atol=5e-5)
    for runs, bounds in (("step", [0.8774, 0.9326]), ("278 kg", [0.9012, 0.9494])):
        r = without[without.runs == runs].ratio_without
        assert np.allclose([r.min(), r.max()], bounds, rtol=0, atol=5e-5)

    per_gauge = pd.DataFrame(gauge_ratio_table(D_pred, measured, study.mode))
    lift = per_gauge.gauge.isin(["g1", "g4", "g5"])
    assert np.allclose([per_gauge[lift].ratio.min(), per_gauge[lift].ratio.max()], [0.9086, 1.0650], rtol=0, atol=5e-5)
    assert np.allclose([per_gauge[~lift].ratio.min(), per_gauge[~lift].ratio.max()], [0.8209, 1.3246],
                       rtol=0, atol=5e-5)
    lift_share = per_gauge[lift & (per_gauge["mode"] == "step")].groupby(["fc", "m"]).damage_share.sum()
    assert np.allclose([lift_share.min(), lift_share.max()], [0.9754, 0.9975], rtol=0, atol=5e-5)

    shares = pd.DataFrame(damage_share_table(measured, study))
    share = shares[(shares.fc == 5) & (shares.m == 5)].set_index("runs").share
    assert np.allclose(share[["two largest step runs", "step runs at 100 bar or more", "run 6"]],
                       [0.8471, 0.9073, 0.2074], rtol=0, atol=5e-5)
    two_runs_m3 = shares[(shares.fc == 5) & (shares.m == 3) & (shares.runs == "two largest step runs")].share
    assert np.isclose(two_runs_m3.item(), 0.5333, rtol=0, atol=5e-5)

    per_run = pd.DataFrame(per_run_ratio_table(D_pred, measured))
    assert np.allclose(per_run["median"], [0.9364, 0.8822, 0.8750, 0.8571], rtol=0, atol=5e-5)
    assert np.allclose(per_run.within_20pct * 108, [77, 47, 87, 64])


def calibration_ratios(study, model, measured, gauges, calibrations):
    """Aggregate ratio over the runs outside each listed calibration: [calibration, (fc, m)]."""
    D = calibrated_damage(model, calibrations, WORKERS)
    return np.array([[ratio(d, measured, [i for i in range(len(study.runs)) if i not in runs], gauges, fc, m)
                      for fc, m in CELLS] for d, runs in zip(D, calibrations)])


def twenty_run_ratios(study, model, measured, gauges):
    """Aggregate ratio over the runs outside each of the 30 calibrations on 20 runs: [draw, (fc, m)]."""
    return calibration_ratios(study, model, measured, gauges, twenty_run_draws(study.payload))


def test_budget_twenty_run_median(study, statics, measured):
    """Calibration budget, K = 20: median ratio 0.97 / 0.97 / 0.92 / 0.96 at (fc, m) =
    (2, 3), (2, 5), (5, 3), (5, 5), with every draw within +-20%."""
    r = twenty_run_ratios(study, statics, measured, slice(None))
    assert np.all(np.abs(np.median(r, 0) - [0.97, 0.97, 0.92, 0.96]) < 0.005)
    assert np.allclose(np.mean((r >= 0.8) & (r <= 1.2), 0), [1.0, 1.0, 1.0, 1.0])


def test_budget_spread_ten_runs_converges(study, statics, measured):
    """Calibration budget, K = 10 (about 44 min): the four-gauge ratio converges in all four (fc, m)
    cells; at m = 5, 28 of 30 draws lie within +-20 % at fc 2 Hz and 27 of 30, the least that converges, at fc 5 Hz."""
    draws = [runs for K, runs in budget_draws(study.payload) if K == 10]
    r = calibration_ratios(study, statics, measured, slice(None), draws)
    assert [converged(r[:, c]) for c in range(len(CELLS))] == [True, True, True, True]
    assert np.allclose(np.mean((r >= 0.8) & (r <= 1.2), 0), [1.0, 28 / 30, 1.0, 27 / 30])


@pytest.mark.parametrize("sensor_set, median_m3, median_m5, converges", [
    ("pressures", 1.22, 1.54, False),
    ("pressures_pose", 0.92, 0.96, True),
])
def test_sensor_set_lift_median(study, measured, sensor_set, median_m3, median_m5, converges):
    """Sensor sets: lift-boom aggregate over the 30 calibrations on 20 runs, fc 5 Hz, m = 3 and 5, and whether it
    converges at both m."""
    model = statics_model([SENSOR_SETS[sensor_set](r.signals) for r in study.runs], study.strain)
    r = twenty_run_ratios(study, model, measured, LIFT_GAUGES)
    assert abs(np.median(r[:, 2]) - median_m3) < 0.005
    assert abs(np.median(r[:, 3]) - median_m5) < 0.005
    assert (converged(r[:, 2]) and converged(r[:, 3])) == converges


@pytest.mark.parametrize("seed, within_m5, rate", [(404, [29 / 30, 0.98], 0.99225), (505, [0.96, 74 / 75], 0.95455)])
def test_fresh_draws_twenty_runs(study, statics, measured, seed, within_m5, rate):
    """Fresh spread draws of 20 runs (about 95 min), 150 per seed: the shares within +-20 % at m = 5 (fc 2, fc 5) and
    how often 30 of the 150 draws meet the criterion in all four cells, the robustness behind the 20-run budget."""
    draws = fresh_spread_draws(study.payload, seed, 20, DRAWS)
    r = calibration_ratios(study, statics, measured, slice(None), draws)
    assert np.allclose(np.mean((r >= 0.8) & (r <= 1.2), 0)[[1, 3]], within_m5)
    assert pass_rate(r) == rate


def test_same_pose_force_ratio(study):
    """results/data/force_ratio.csv: against the 180 kg runs in the same pose, the net lift force of 528,587 of the
    534,044 samples of 278 kg has median 1.244 and p10-p90 1.130-1.356; the 180 kg runs against themselves have median
    1."""
    ratios = same_pose_force_ratio(study.runs)
    assert len(ratios[278]) == 528587
    assert np.allclose(np.quantile(ratios[278], [0.1, 0.5, 0.9]), [1.130, 1.244, 1.356], rtol=0, atol=5e-4)
    assert abs(np.median(ratios[180]) - 1) < 1e-12


def test_statics_lines_and_boom_mode(study):
    """In 41 pose bins with quasi-static 95, 180 and 278 kg samples, the line fitted on the lighter payloads
    predicts the 278 kg net lift force with a median relative error of 0.8 % and the lift-boom strain from that force
    with 1.9, 1.5 and 0.7 % (gauges 1, 4, 5). The median first boom mode after lift-valve steps at lift
    angles of 10-40 deg spans 1.88-3.73 Hz over jib programs and payloads."""
    L = statics_lines(study.runs, study.strain)
    assert len(L) == 41
    medians = L[["force_error", "strain_error_g1", "strain_error_g4", "strain_error_g5"]].median().values
    assert np.allclose(medians, [0.0080, -0.0191, -0.0154, -0.0072], rtol=0, atol=5e-5)
    mode = boom_mode(study.runs, study.strain).frequency
    assert np.allclose([mode.min(), mode.max()], [1.88, 3.725], rtol=0, atol=5e-4)


def test_pose_bandwidth_below_the_inclinometer_cutoff(study):
    """From the gyros alone, 99.9 % of the boom angle power lies below 1.35 Hz (lift boom) and 1.55 Hz (jib), under
    the 2 Hz inclinometer low-pass."""
    B = pose_bandwidth(study.runs).set_index("boom").frequency_999
    assert np.allclose(B[["lift boom", "jib"]].values, [1.352, 1.550], rtol=0, atol=2e-3)
    assert (B < 2.0).all()


def test_run6_vibration_passed_by_the_inclinometer_low_pass(study):
    """Run 6's booms oscillate at 1.61 Hz, where the 2 Hz inclinometer low-pass keeps 71 % of the amplitude."""
    V = run6_vibration(study.runs[study.run6])
    assert np.allclose(V.frequency, 1.606, rtol=0, atol=0.03)
    assert np.allclose(V.amplitude_passed, 0.708, rtol=0, atol=0.002)


def test_statics_ratio_under_other_inclinometer_cutoffs():
    """results/statics/cutoff.csv: with the inclinometer low-pass at 1, 1.5, 2, 3 or 5 Hz or none, the statics model's
    held-out ratio over each run type and over 278 kg stays within 0.9094-1.0529 at fc 2 and 5 Hz and m = 3 and 5,
    while over 180 kg it spans 0.7357-0.9646 and over run 6 alone 0.5254-1.2096. The 2 Hz rows of the run types are
    the reported ratios (results/statics/ratio.csv)."""
    T = pd.DataFrame([row for cutoff in ANGLE_CUTOFFS for row in cutoff_rows(cutoff)])
    spread = {runs: (T[T.runs.isin(runs)].ratio.min(), T[T.runs.isin(runs)].ratio.max())
              for runs in (("step", "trajectory", "278 kg"), ("180 kg",), ("run 6",))}
    assert np.allclose(list(spread.values()), [[0.9094, 1.0529], [0.7357, 0.9646], [0.5254, 1.2096]], rtol=0, atol=5e-5)
    reported = pd.read_csv(Path(__file__).resolve().parents[1] / "results" / "statics" / "ratio.csv").ratio
    at_2Hz = T[(T.angle_cutoff == "2 Hz") & T.runs.isin(["step", "trajectory"])].ratio
    assert np.allclose(at_2Hz.values, reported.values, rtol=0, atol=1e-12)


def test_pressure_composition_within_the_training_range(study):
    """results/sequence/pressure_composition_coverage.csv: one of the 534,044 samples of 278 kg has its pressure
    composition p/|p| outside the range of the other payloads in some component. The share outside their 0.5-99.5 %
    range is 4.93 % for 278 kg and 4.61-5.73 % for the other payloads, against 10.6 % for run 6."""
    coverage = coverage_table(study).set_index("held")
    heavy = coverage.loc["278 kg"]
    assert heavy.held_samples == 534044 and round(heavy.outside_min_max * heavy.held_samples) == 1
    C = coverage.outside_q005_q995
    assert np.isclose(C["278 kg"], 0.0493, rtol=0, atol=5e-5)
    assert np.allclose([C[["95 kg", "148 kg", "180 kg"]].min(), C[["95 kg", "148 kg", "180 kg"]].max()],
                       [0.0461, 0.0573], rtol=0, atol=5e-5)
    assert np.isclose(C["run 6"], 0.1060, rtol=0, atol=5e-4)


def test_278kg_above_the_training_runs(study):
    """At most 7.3 % of the 278 kg samples exceed the same-pose maximum of the other payloads in the net
    lift force or a chamber pressure (PB2, 7.32 %), while 22 gauge-5 cycles beyond every training cycle carry 56.2 % of
    its m = 5 damage at fc 5 Hz (51.4-63.1 % over the four gauges)."""
    E = same_pose_envelope(study.runs)
    assert abs(E[E.payload == 278].above_max.max() - 0.0732) < 5e-5
    B = cycles_beyond_training(study)
    heavy = B[B.payload == 278].set_index("gauge")
    assert heavy.loc["g5", "cycles_beyond"] == 22
    assert np.allclose([heavy.loc["g5", "damage_share_m5"], heavy.damage_share_m5.min(), heavy.damage_share_m5.max()],
                       [0.562, 0.514, 0.631], rtol=0, atol=5e-4)
