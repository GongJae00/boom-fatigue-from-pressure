"""Hold-out validation of the statics model: every run is predicted by the model calibrated on all runs of the other
payloads, and the damage ratio is pooled over the four gauges and over the runs of one run type or of one payload.

The two largest step runs (damage.share.largest_runs) can decide a pooled ratio, so the ratios over the step runs and
over 278 kg are also given without them. The ratio of each gauge, and of each run on its own, shows the spread under
the pooled ratios. run_damage.csv keeps each run's measured and held-out predicted damage per gauge and (fc, m).
"""
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import pandas as pd

from damage.miner import CELLS, CUTOFFS, EXPONENTS, damage_table, measured_damage
from damage.ratio import ratio
from damage.share import largest_runs
from data.runs import GAUGE_NAMES, supply_pressure
from data.study import WORKERS, held_out, load_study
from statics.model import statics_inputs, statics_model

RESULTS = Path(__file__).resolve().parents[1] / "results" / "statics"
MODES = ("step", "trajectory")


def held_out_strain(model, payload):
    """Predicted strain of every run from the statics model calibrated on all runs of the other payloads."""
    predicted = [None] * len(payload)
    for P in sorted(set(payload)):
        calibration, held = held_out(payload, P)
        coefficients = model.calibrate(calibration)
        for i in held:
            predicted[i] = model.strain(i, coefficients)
    return predicted


def ratio_table(D_pred, D_meas, mode):
    """Four-gauge damage ratio over all runs of each run type, per (fc, m) cell, as rows."""
    return [dict(mode=run_mode, fc=fc, m=m, ratio=ratio(D_pred, D_meas, mode == run_mode, slice(None), fc, m))
            for run_mode in MODES for fc, m in CELLS]


def payload_ratio_table(D_pred, D_meas, payload):
    """Four-gauge damage ratio over all runs of each payload, per (fc, m) cell, as rows."""
    return [dict(payload=P, fc=fc, m=m, ratio=ratio(D_pred, D_meas, payload == P, slice(None), fc, m))
            for P in sorted(set(payload)) for fc, m in CELLS]


def without_largest_runs_table(D_pred, D_meas, mode, payload, names):
    """Four-gauge ratio over the step runs and over the 278 kg runs, with all runs and without largest_runs, per
    (fc, m), as rows; each row names the runs left out and their share of the step-run measured damage at that
    (fc, m)."""
    left_out = largest_runs(D_meas, mode)
    kept = ~np.isin(np.arange(len(mode)), left_out)
    rows = []
    for runs_set, runs in (("step", mode == "step"), ("278 kg", payload == 278)):
        for fc, m in CELLS:
            k, j = CUTOFFS.index(fc), EXPONENTS.index(m)
            left_out_share = D_meas[left_out][..., k, j].sum() / D_meas[mode == "step"][..., k, j].sum()
            rows.append(dict(runs=runs_set, fc=fc, m=m, ratio=ratio(D_pred, D_meas, runs, slice(None), fc, m),
                             ratio_without=ratio(D_pred, D_meas, runs & kept, slice(None), fc, m),
                             left_out=" ".join(names[i] for i in left_out), left_out_share=left_out_share))
    return rows


def gauge_ratio_table(D_pred, D_meas, mode):
    """Damage ratio of each gauge over all runs of each run type, per (fc, m), with the gauge's share of the measured
    damage of all runs at that (fc, m), as rows."""
    rows = []
    for g, gauge in enumerate(GAUGE_NAMES):
        for run_mode in MODES:
            for fc, m in CELLS:
                k, j = CUTOFFS.index(fc), EXPONENTS.index(m)
                rows.append(dict(gauge=gauge, mode=run_mode, fc=fc, m=m,
                                 ratio=ratio(D_pred, D_meas, mode == run_mode, [g], fc, m),
                                 damage_share=D_meas[:, g, k, j].sum() / D_meas[..., k, j].sum()))
    return rows


def per_run_ratio_table(D_pred, D_meas):
    """Four-gauge damage ratio of each run on its own, per (fc, m), as rows: its median over the runs and the share of
    runs within +-20 %."""
    rows = []
    for fc, m in CELLS:
        k, j = CUTOFFS.index(fc), EXPONENTS.index(m)
        per_run = D_pred[..., k, j].sum(1) / D_meas[..., k, j].sum(1)
        within = (per_run >= 0.8) & (per_run <= 1.2)
        rows.append(dict(fc=fc, m=m, median=np.median(per_run), within_20pct=np.mean(within)))
    return rows


def run_damage(runs, measured, predicted):
    """One row per run, gauge and (fc, m): the run's name, payload, run type and supply pressure, its measured damage
    and its held-out predicted damage."""
    return pd.DataFrame([dict(run=i, name=r.name, payload=r.payload, mode=r.mode,
                              supply_pressure=supply_pressure(r.name), gauge=gauge, fc=fc, m=m,
                              D_meas=measured[i, g, CUTOFFS.index(fc), EXPONENTS.index(m)],
                              D_pred=predicted[i, g, CUTOFFS.index(fc), EXPONENTS.index(m)])
                         for i, r in enumerate(runs) for g, gauge in enumerate(GAUGE_NAMES) for fc, m in CELLS])


def main():
    study = load_study(WORKERS)
    model = statics_model([statics_inputs(r.signals) for r in study.runs], study.strain)
    measured = measured_damage(study.strain, WORKERS)
    with get_context("fork").Pool(WORKERS) as pool:
        D_pred = np.array(pool.map(damage_table, held_out_strain(model, study.payload)))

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

    run_damage(study.runs, measured, D_pred).to_csv(RESULTS / "run_damage.csv", index=False)


if __name__ == "__main__":
    main()
