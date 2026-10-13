"""Damage ratio Sum D_pred / Sum D_meas of the statics model against the gauges' R_min reference.

Held-out payload (leave one payload out): each run is predicted by the map fitted on all runs of the other payloads.
The ratio sums damage over the four gauges and over the runs of one mode, and over all runs of each payload, step and
trajectory runs together. The two step runs that carry the most measured damage at fc 5 Hz and m = 5 (the 278 kg
TH1 0-45 runs at 100 bar, about two thirds of all step-run damage there) can decide a pooled ratio, so the ratios are
also given without them. Run as `python -m damage.ratio`; writes results/damage/ratio.csv (per mode),
results/damage/ratio_payload.csv (per payload), results/damage/ratio_without_largest_runs.csv (step runs and 278 kg
runs, with and without those two runs, with their names and damage share), results/damage/ratio_gauge.csv (per gauge
and mode, with the gauge's share of the measured damage), results/damage/ratio_per_run.csv (the ratio of each run on
its own, as its median over runs and the share of runs within +-20 %), results/damage/damage_share.csv (the share of a payload's
measured damage carried by the runs the paper names: the two largest step runs and the step runs supplied at 100 bar
or more within 278 kg, run 6 within 180 kg) and
results/damage/run_damage.csv: per run and gauge its name, payload, mode and supply pressure and the measured and the
held-out predicted damage at each (fc, m), the record behind the run counts and the damage shares of runs.
"""
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import pandas as pd

from damage.miner import CELLS, CUTOFFS, EXPONENTS, damage_table, measured_damage
from data.runs import GAUGE_NAMES, RUN6, supply_pressure
from data.study import WORKERS, load_study
from strain.inputs import map_inputs
from strain.map import calibrate, fit, make_design, predict

RESULTS = Path(__file__).resolve().parents[1] / "results" / "damage"
pool_design = None  # the map design the forked pool workers of outside_damage read


def ratio(D_pred, D_meas, runs, gauges, fc, m):
    """Aggregate damage ratio sum D_pred / sum D_meas over the given runs and gauges at (fc, m)."""
    k, j = CUTOFFS.index(fc), EXPONENTS.index(m)
    runs = np.asarray(runs)
    return D_pred[runs][:, gauges, k, j].sum() / D_meas[runs][:, gauges, k, j].sum()


def converged(ratios, median_range=(0.9, 1.1), draw_range=(0.8, 1.2), axis=None):
    """Convergence criterion on damage ratios over draws (along axis): median in median_range, >= 90% of draws in
    draw_range."""
    ratios = np.asarray(ratios)
    within = (ratios >= draw_range[0]) & (ratios <= draw_range[1])
    median = np.median(ratios, axis=axis)
    return (median_range[0] <= median) & (median <= median_range[1]) & (np.mean(within, axis=axis) >= 0.9 - 1e-9)


def ratio_table(D_pred, D_meas, mode):
    """Four-gauge damage ratio over all runs of each mode, per (fc, m) cell, as rows."""
    return [dict(mode=run_mode, fc=fc, m=m, ratio=ratio(D_pred, D_meas, mode == run_mode, slice(None), fc, m))
            for run_mode in ("step", "trajectory") for fc, m in CELLS]


def payload_ratio_table(D_pred, D_meas, payload):
    """Four-gauge damage ratio over all runs of each payload, per (fc, m) cell, as rows."""
    return [dict(payload=P, fc=fc, m=m, ratio=ratio(D_pred, D_meas, payload == P, slice(None), fc, m))
            for P in sorted(set(payload)) for fc, m in CELLS]


def predicted_damage(design, fitted, runs):
    """D_pred [run, gauge, fc, m] for the listed runs under a fitted map; NaN for all other runs."""
    _, intercept = fitted
    D = np.full((len(design.Z), len(intercept), len(CUTOFFS), len(EXPONENTS)), np.nan)
    for i in runs:
        D[i] = damage_table(predict(design, i, fitted))
    return D


def outside_damage(calibration):
    """D_pred of the map fitted on the calibration runs, for every other run (NaN on the calibration runs)."""
    others = [i for i in range(len(pool_design.Z)) if i not in calibration]
    return predicted_damage(pool_design, fit(pool_design, list(calibration)), others)


def calibrated_damage(map_design, calibrations, workers):
    """outside_damage of the map calibrated on each listed set of runs, in the order of the sets."""
    global pool_design
    pool_design = map_design
    with get_context("fork").Pool(workers) as pool:
        return pool.map(outside_damage, calibrations)


def held_out(payload, P):
    """(calibration runs, held-out runs) with payload P held out: every run of the other payloads, and the runs of P."""
    return np.flatnonzero(payload != P).tolist(), np.flatnonzero(payload == P).tolist()


def held_out_payload(payload, calibrate_on):
    """Predicted strain of every run from the model calibrated on all runs of the other payloads.

    `calibrate_on(runs)` fits the model on the listed runs and returns it as a function run -> strain.
    """
    predicted = [None] * len(payload)
    for P in sorted(set(payload)):
        calibration, held = held_out(payload, P)
        predict_run = calibrate_on(calibration)
        for i in held:
            predicted[i] = predict_run(i)
    return predicted


def largest_runs(D_meas, mode, count=2):
    """The `count` step runs that carry the most four-gauge measured damage at fc 5 Hz, m = 5, largest first."""
    k, j = CUTOFFS.index(5), EXPONENTS.index(5)
    step = np.flatnonzero(mode == "step")
    return step[np.argsort(-D_meas[step][:, :, k, j].sum(1))[:count]]


def without_largest_runs_table(D_pred, D_meas, mode, payload, names):
    """Four-gauge ratio over the step runs and over the 278 kg runs, with all runs and without largest_runs, per (fc, m),
    as rows; each row names the runs left out and their share of the step-run measured damage at that (fc, m)."""
    left_out = largest_runs(D_meas, mode)
    kept = ~np.isin(np.arange(len(mode)), left_out)
    rows = []
    for runs_set, runs in (("step", mode == "step"), ("278 kg", payload == 278)):
        for fc, m in CELLS:
            k, j = CUTOFFS.index(fc), EXPONENTS.index(m)
            rows.append(dict(runs=runs_set, fc=fc, m=m, ratio=ratio(D_pred, D_meas, runs, slice(None), fc, m),
                             ratio_without=ratio(D_pred, D_meas, runs & kept, slice(None), fc, m),
                             left_out=" ".join(names[i] for i in left_out),
                             left_out_share=D_meas[left_out][..., k, j].sum() / D_meas[mode == "step"][..., k, j].sum()))
    return rows


def gauge_ratio_table(D_pred, D_meas, mode):
    """Damage ratio of each gauge over all runs of each mode, per (fc, m), with the gauge's share of the measured damage
    of all runs at that (fc, m), as rows."""
    rows = []
    for g, gauge in enumerate(GAUGE_NAMES):
        for run_mode in ("step", "trajectory"):
            for fc, m in CELLS:
                k, j = CUTOFFS.index(fc), EXPONENTS.index(m)
                rows.append(dict(gauge=gauge, mode=run_mode, fc=fc, m=m,
                                 ratio=ratio(D_pred, D_meas, mode == run_mode, [g], fc, m),
                                 damage_share=D_meas[:, g, k, j].sum() / D_meas[..., k, j].sum()))
    return rows


def per_run_ratio_table(D_pred, D_meas):
    """Four-gauge damage ratio of each run on its own, per (fc, m), as rows: its median over the runs and the share of
    runs within +-20 %, the spread under the pooled ratios."""
    rows = []
    for fc, m in CELLS:
        k, j = CUTOFFS.index(fc), EXPONENTS.index(m)
        per_run = D_pred[..., k, j].sum(1) / D_meas[..., k, j].sum(1)
        rows.append(dict(fc=fc, m=m, median=np.median(per_run), within_20pct=np.mean((per_run >= 0.8) & (per_run <= 1.2))))
    return rows


def damage_share_table(D_meas, mode, payload, names):
    """Share of a payload's four-gauge measured damage carried by the runs the paper names, per (fc, m), as rows: within
    278 kg the two largest step runs (largest_runs) and the step runs supplied at 100 bar or more, within 180 kg run 6."""
    supply = np.array([supply_pressure(name) for name in names])
    named = (("278 kg", "two largest step runs", payload == 278, np.isin(np.arange(len(mode)), largest_runs(D_meas, mode))),
             ("278 kg", "step runs at 100 bar or more", payload == 278, (mode == "step") & (supply >= 100)),
             ("180 kg", "run 6", payload == 180, np.array([name.startswith(RUN6) for name in names])))
    rows = []
    for payload_runs, runs_named, of_payload, selected in named:
        for fc, m in CELLS:
            k, j = CUTOFFS.index(fc), EXPONENTS.index(m)
            rows.append(dict(payload=payload_runs, runs=runs_named, count=int((of_payload & selected).sum()), fc=fc, m=m,
                             share=D_meas[of_payload & selected][..., k, j].sum() / D_meas[of_payload][..., k, j].sum()))
    return rows


def run_damage(runs, measured, predicted):
    """One row per run, gauge and (fc, m): the run's design fields, its measured damage and its held-out predicted
    damage."""
    return pd.DataFrame([dict(run=i, name=r.name, payload=r.payload, mode=r.mode, supply_pressure=supply_pressure(r.name),
                              gauge=gauge, fc=fc, m=m, D_meas=measured[i, g, CUTOFFS.index(fc), EXPONENTS.index(m)],
                              D_pred=predicted[i, g, CUTOFFS.index(fc), EXPONENTS.index(m)])
                         for i, r in enumerate(runs) for g, gauge in enumerate(GAUGE_NAMES) for fc, m in CELLS])


def main():
    study = load_study(WORKERS)
    design = make_design(map_inputs(study.runs, "pressures_pose"), study.strain)
    measured = measured_damage(study.strain, WORKERS)

    predictions = held_out_payload(study.payload, lambda calibration: calibrate(design, calibration))
    with get_context("fork").Pool(WORKERS) as pool:
        D_pred = np.array(pool.map(damage_table, predictions))

    T = pd.DataFrame(ratio_table(D_pred, measured, study.mode))
    T.to_csv(RESULTS / "ratio.csv", index=False)
    print(T.pivot_table(index=["mode", "m"], columns="fc", values="ratio", sort=False).round(4))

    per_payload = pd.DataFrame(payload_ratio_table(D_pred, measured, study.payload))
    per_payload.to_csv(RESULTS / "ratio_payload.csv", index=False)
    print(per_payload.pivot_table(index=["payload", "m"], columns="fc", values="ratio", sort=False).round(4))

    names = [r.name for r in study.runs]
    without = pd.DataFrame(without_largest_runs_table(D_pred, measured, study.mode, study.payload, names))
    without.to_csv(RESULTS / "ratio_without_largest_runs.csv", index=False)
    print(without.drop(columns="left_out").round(4).to_string(index=False))

    per_gauge = pd.DataFrame(gauge_ratio_table(D_pred, measured, study.mode))
    per_gauge.to_csv(RESULTS / "ratio_gauge.csv", index=False)
    print(per_gauge.groupby("gauge")[["ratio", "damage_share"]].agg(["min", "max"]).round(4))

    per_run = pd.DataFrame(per_run_ratio_table(D_pred, measured))
    per_run.to_csv(RESULTS / "ratio_per_run.csv", index=False)
    print(per_run.round(4).to_string(index=False))

    shares = pd.DataFrame(damage_share_table(measured, study.mode, study.payload, names))
    shares.to_csv(RESULTS / "damage_share.csv", index=False)
    print(shares.round(4).to_string(index=False))
    run_damage(study.runs, measured, D_pred).to_csv(RESULTS / "run_damage.csv", index=False)


if __name__ == "__main__":
    main()
