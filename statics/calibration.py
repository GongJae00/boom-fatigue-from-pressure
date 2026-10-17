"""Calibration budget: how many gauged runs the statics model needs.

A calibration on a draw of runs predicts every other run, and its four-gauge damage ratio pools those runs, per (fc, m).
Criterion, fixed before the budget was computed: over a set of calibrations, the median ratio lies in [0.9, 1.1] and
at least 90 % of the ratios lie in [0.8, 1.2]. The budget is the smallest K whose 30 draws of K runs spread over 95, 180
and 278 kg (data.draws.budget_draws; K = 1: every pool run alone) meet the criterion in all four (fc, m) cells.
"""
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import pandas as pd

from damage.miner import CELLS, CUTOFFS, EXPONENTS, damage_table, measured_damage
from damage.ratio import ratio
from data.draws import budget_draws
from data.study import WORKERS, load_study
from statics.model import statics_inputs, statics_model

RESULTS = Path(__file__).resolve().parents[1] / "results" / "statics"
worker_model = None  # the statics model of calibrated_damage in each forked worker


def converged(ratios, axis=None):
    """The criterion on the damage ratios of a set of calibrations (along axis)."""
    ratios = np.asarray(ratios)
    within = (ratios >= 0.8) & (ratios <= 1.2)
    median = np.median(ratios, axis=axis)
    return (0.9 <= median) & (median <= 1.1) & (np.mean(within, axis=axis) >= 0.9 - 1e-9)


def outside_damage(calibration):
    """D_pred [run, gauge, fc, m] of the statics model calibrated on the listed runs, for every other run; NaN on the
    calibration runs."""
    coefficients = worker_model.calibrate(list(calibration))
    D = np.full((len(worker_model.inputs), len(coefficients[1]), len(CUTOFFS), len(EXPONENTS)), np.nan)
    for i in range(len(worker_model.inputs)):
        if i not in calibration:
            D[i] = damage_table(worker_model.strain(i, coefficients))
    return D


def receive(model):
    global worker_model
    worker_model = model


def calibrated_damage(model, calibrations, workers):
    """outside_damage of each listed calibration, in their order. Each forked worker receives the model, with the
    inputs of every run, once through the pool's initializer rather than with every calibration."""
    with get_context("fork").Pool(workers, initializer=receive, initargs=(model,)) as pool:
        return pool.map(outside_damage, calibrations)


def runs_to_converge(T):
    """(smallest K whose draws converge in all four (fc, m) cells, median calibration minutes of those draws)."""
    for K in sorted(T.calibration_runs.unique()):
        d = T[T.calibration_runs == K]
        if all(converged(d[(d.fc == fc) & (d.m == m)].ratio) for fc, m in CELLS):
            return K, d.calibration_minutes.median()
    return None, np.nan


def main():
    study = load_study(WORKERS)
    model = statics_model([statics_inputs(r.signals) for r in study.runs], study.strain)
    measured = measured_damage(study.strain, WORKERS)
    draws = budget_draws(study.payload)
    D_out = calibrated_damage(model, [runs for _, runs in draws], WORKERS)

    rows = []
    for d, ((K, runs), D_pred) in enumerate(zip(draws, D_out)):
        others = [i for i in range(len(study.runs)) if i not in runs]
        for fc, m in CELLS:
            rows.append(dict(draw=d, calibration_runs=K, calibration_minutes=study.minutes[list(runs)].sum(), fc=fc,
                             m=m, ratio=ratio(D_pred, measured, others, slice(None), fc, m)))
    T = pd.DataFrame(rows)
    T.to_csv(RESULTS / "budget_draws.csv.gz", index=False, compression={"method": "gzip", "mtime": 0})

    K, minutes = runs_to_converge(T)
    pd.DataFrame([dict(runs_to_converge=K, minutes_to_converge=minutes)]).to_csv(RESULTS / "budget.csv", index=False)
    print(T.groupby(["calibration_runs", "fc", "m"]).agg(
        median=("ratio", "median"), within_20pct=("ratio", lambda v: v.between(.8, 1.2).mean()),
        minutes=("calibration_minutes", "median")).round(3).to_string())
    print("converges at", K, "runs,", round(minutes, 1), "min")


if __name__ == "__main__":
    main()
