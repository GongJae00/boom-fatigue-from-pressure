"""Strain R^2 and damage ratio of every trained sequence model and of M0, per held-out fold.

Each (model, seed, fold) row scores the fold's held-out runs:
- R2_lift: the strain R^2 of gauges 1, 4, 5, each the median over the runs, averaged;
- damage ratio sum D_pred / sum D_meas at fc 5 Hz and m = 3 and 5, over the four gauges (all) and the lift boom
  (lift);
- on the 180 kg fold, the four-gauge m = 5 ratio of run 6 alone. In run 6, the largest lift-valve step, the two
  lift-chamber pressures oscillate at 1.6 Hz and reach far beyond every other run on the scale the statics head sees
  (sequence.head_coefficients records it), so its damage is reported apart;
- the four-gauge m = 5 ratio over the held-out step runs whose supply pressure (PS in the run name) also occurs among
  the training step runs. On the 278 kg fold these are the runs at 90 bar: the 278 kg step runs at 100-130 bar have no
  counterpart in training, so this column separates the payload from the supply pressure.
M0 (strain/map.py) is fitted per seed and fold on
exactly the runs the sequence models of that seed train on (validation runs excluded), so each M0 row compares like
with like. Every stored model is checked against the fingerprint of the channels it is scored on. Run as
`SEQUENCE_MODELS_DIR=... python -m sequence.ratio`; writes results/sequence/ratio.csv.
"""
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import pandas as pd

from damage.miner import damage_table, measured_damage
from damage.ratio import ratio
from data.runs import LIFT_GAUGES, RUN6, supply_pressure
from data.study import WORKERS, load_study
from sequence.models import TABLE_MODELS, channel_fingerprint, channels
from sequence.train import FOLDS, SEEDS, fold_runs, stored_record, training_runs
from statics.model import statics_inputs, statics_model

RESULTS = Path(__file__).resolve().parents[1] / "results" / "sequence"


def r2(strain, prediction):
    """Strain R^2 per gauge of one run, 1 - SSE / SST with SST about the run's own mean."""
    return 1 - np.sum((strain - prediction) ** 2, axis=0) / np.sum((strain - strain.mean(0)) ** 2, axis=0)


def fold_row(study, D_meas, predicted, D_pred, runs, run6, supply_runs):
    """Scores of the predicted strain of the listed runs; predicted and its damage D_pred [run, gauge, fc, m] are
    indexed by run. supply_runs: the listed step runs at a supply pressure of the training step runs."""
    R2 = np.median([r2(study.strain[i], predicted[i]) for i in runs], 0)
    row = dict(runs=len(runs), R2_lift=R2[LIFT_GAUGES].mean())
    for m in (3, 5):
        row[f"all_m{m}"] = ratio(D_pred, D_meas, runs, slice(None), 5, m)
        row[f"lift_m{m}"] = ratio(D_pred, D_meas, runs, LIFT_GAUGES, 5, m)
    if run6 in runs:
        row["run6_all_m5"] = ratio(D_pred, D_meas, [run6], slice(None), 5, 5)
    row["all_m5_training_supply"] = ratio(D_pred, D_meas, supply_runs, slice(None), 5, 5)
    return row


def training_supply_runs(study, held):
    """The held-out step runs `held` whose supply pressure (PS in the run name) occurs among the step runs outside them,
    the training step runs."""
    supply = [supply_pressure(r.name) for r in study.runs]
    step = [r.mode == "step" for r in study.runs]
    training = {supply[i] for i in range(len(study.runs)) if step[i] and i not in held}
    return [i for i in held if step[i] and supply[i] in training]


def prediction_damage(predicted):
    """damage_table of a stored float32 prediction, converted to float64 before it is filtered."""
    return damage_table(predicted.astype(float))


def m0_predictions(study, model, fold, seed):
    """Held-out strain of M0 fitted on the training runs of the sequence models of this fold and seed."""
    coefficients = model.calibrate(training_runs(study.payload, fold, seed)[0])
    return {i: model.strain(i, coefficients) for i in fold_runs(study.payload, fold)[1]}


def main():
    study = load_study(WORKERS)
    D_meas = measured_damage(study.strain, WORKERS)
    run6 = next(i for i, r in enumerate(study.runs) if r.name.startswith(RUN6))
    design = statics_model([statics_inputs(r.signals) for r in study.runs], study.strain)
    fingerprint = channel_fingerprint([channels(r) for r in study.runs])

    predictions = {("M0", seed): {fold: m0_predictions(study, design, fold, seed) for fold in FOLDS} for seed in SEEDS}
    for model in TABLE_MODELS:
        for seed in SEEDS:
            predictions[model, seed] = {}
            for fold in FOLDS:
                stored = stored_record(f"{model}_s{seed}_P{fold}", fingerprint)
                predictions[model, seed][fold] = {i: stored[str(i)] for i in fold_runs(study.payload, fold)[1]}

    # The damage of every held-out prediction, in one pass over the process pool.
    held = [(model, seed, fold, i) for (model, seed), by_fold in predictions.items() for fold in by_fold
            for i in fold_runs(study.payload, fold)[1]]
    with get_context("fork").Pool(WORKERS) as pool:
        damage = pool.map(prediction_damage, [predictions[model, seed][fold][i] for model, seed, fold, i in held])
    D_pred = {(model, seed, fold): np.full(D_meas.shape, np.nan) for model, seed, fold, _ in held}
    for (model, seed, fold, i), D in zip(held, damage):
        D_pred[model, seed, fold][i] = D

    rows = []
    for (model, seed), by_fold in predictions.items():
        for fold, predicted in by_fold.items():
            runs = fold_runs(study.payload, fold)[1]
            rows.append(dict(model=model, seed=seed, fold=fold,
                             **fold_row(study, D_meas, predicted, D_pred[model, seed, fold], runs, run6,
                                        training_supply_runs(study, runs))))
    T = pd.DataFrame(rows)
    T.to_csv(RESULTS / "ratio.csv", index=False)

    columns = ["R2_lift", "all_m3", "all_m5", "lift_m5", "run6_all_m5"]
    print(T.groupby(["fold", "model"], sort=False)[columns].agg(["median", "min", "max"]).round(3).to_string())


if __name__ == "__main__":
    main()
