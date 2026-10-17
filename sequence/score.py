"""Scores of the trained sequence models and of the statics model on each held-out fold, and the criteria applied to
them.

Each (model, seed, fold) row scores the fold's held-out runs:
- R2_lift: the strain R^2 of gauges 1, 4, 5, each the median over the runs, averaged;
- the damage ratio at fc 5 Hz and m = 3 and 5, over the four gauges (all) and over the lift boom (lift);
- on the 180 kg fold, the four-gauge m = 5 ratio of run 6 alone, the largest lift-valve step, whose boom oscillates at
  1.6 Hz;
- the four-gauge m = 5 ratio over the held-out step runs whose supply pressure (PS in the run name) also occurs among
  the training step runs: on the 278 kg fold the runs at 90 bar, which separates the payload from the 100-130 bar
  supply pressures that no training step run has.
The statics model (model "M0") is calibrated per seed and fold on exactly the runs the sequence models of that seed
train on (validation runs excluded), so each of its rows compares like with like.

Criteria: the in-range gate requires the seed-median R2_lift on the 95 and on the 180 kg fold to reach the statics
model's minus GATE_MARGIN. A held-out damage ratio within ALLOWANCE_BAND counts as an accurate damage estimate; the band
was fixed after the LSTM and Transformer heads' results and before the ReLU TCN, LTI SSM and Mamba-2 heads were
trained.

Run as `SEQUENCE_MODELS_DIR=... python -m sequence.score`.
"""
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import pandas as pd

from damage.miner import damage_table, measured_damage
from damage.ratio import ratio
from data.runs import LIFT_GAUGES, supply_pressure
from data.study import WORKERS, held_out, load_study
from sequence.models import TABLE_MODELS, channel_fingerprint, channels
from sequence.train import FOLDS, SEEDS, stored_record, training_runs
from statics.model import statics_inputs, statics_model

RESULTS = Path(__file__).resolve().parents[1] / "results" / "sequence"
GATE_MARGIN = 0.02
ALLOWANCE_BAND = (0.85, 1.15)


def r2(strain, prediction):
    """Strain R^2 per gauge of one run, 1 - SSE / SST with SST about the run's own mean."""
    return 1 - np.sum((strain - prediction) ** 2, axis=0) / np.sum((strain - strain.mean(0)) ** 2, axis=0)


def training_supply_runs(study, held):
    """The held-out step runs `held` whose supply pressure (PS in the run name) occurs among the step runs outside them,
    the training step runs."""
    supply = [supply_pressure(r.name) for r in study.runs]
    step = [r.mode == "step" for r in study.runs]
    training = {supply[i] for i in range(len(study.runs)) if step[i] and i not in held}
    return [i for i in held if step[i] and supply[i] in training]


def fold_row(study, D_meas, predicted, D_pred, runs):
    """Scores of the predicted strain of the held-out runs; predicted and its damage D_pred [run, gauge, fc, m] are
    indexed by run."""
    R2 = np.median([r2(study.strain[i], predicted[i]) for i in runs], 0)
    row = dict(runs=len(runs), R2_lift=R2[LIFT_GAUGES].mean())
    for m in (3, 5):
        row[f"all_m{m}"] = ratio(D_pred, D_meas, runs, slice(None), 5, m)
        row[f"lift_m{m}"] = ratio(D_pred, D_meas, runs, LIFT_GAUGES, 5, m)
    if study.run6 in runs:
        row["run6_all_m5"] = ratio(D_pred, D_meas, [study.run6], slice(None), 5, 5)
    row["all_m5_training_supply"] = ratio(D_pred, D_meas, training_supply_runs(study, runs), slice(None), 5, 5)
    return row


def prediction_damage(predicted):
    """damage_table of a stored float32 prediction, converted to float64 before it is filtered."""
    return damage_table(predicted.astype(float))


def statics_predictions(study, statics, fold, seed):
    """Held-out strain of the statics model calibrated on the training runs of the sequence models of this fold and
    seed."""
    coefficients = statics.calibrate(training_runs(study.payload, fold, seed)[0])
    return {i: statics.strain(i, coefficients) for i in held_out(study.payload, fold)[1]}


def score(study, D_meas, predictions):
    """fold_row of every fit, in the order of `predictions` {(model, seed, fold): {held-out run: strain [n, 4]}}. The
    damage of every prediction is counted in one pass over the process pool."""
    held = [(fit, i) for fit, predicted in predictions.items() for i in predicted]
    with get_context("fork").Pool(WORKERS) as pool:
        damage = pool.map(prediction_damage, [predictions[fit][i] for fit, i in held])
    D_pred = {fit: np.full(D_meas.shape, np.nan) for fit in predictions}
    for (fit, i), D in zip(held, damage):
        D_pred[fit][i] = D
    return [fold_row(study, D_meas, predicted, D_pred[fit], held_out(study.payload, fit[2])[1])
            for fit, predicted in predictions.items()]


def main():
    study = load_study(WORKERS)
    D_meas = measured_damage(study.strain, WORKERS)
    statics = statics_model([statics_inputs(r.signals) for r in study.runs], study.strain)
    fingerprint = channel_fingerprint([channels(r) for r in study.runs])

    predictions = {("M0", seed, fold): statics_predictions(study, statics, fold, seed)
                   for seed in SEEDS for fold in FOLDS}
    for name in TABLE_MODELS:
        for seed in SEEDS:
            for fold in FOLDS:
                record = stored_record(name, seed, fold, fingerprint)
                predictions[name, seed, fold] = {i: record[str(i)] for i in held_out(study.payload, fold)[1]}
    T = pd.DataFrame([dict(model=name, seed=seed, fold=fold, **row)
                      for (name, seed, fold), row in zip(predictions, score(study, D_meas, predictions))])
    T.to_csv(RESULTS / "ratio.csv", index=False)

    columns = ["R2_lift", "all_m3", "all_m5", "lift_m5", "run6_all_m5"]
    print(T.groupby(["fold", "model"], sort=False)[columns].agg(["median", "min", "max"]).round(3).to_string())


if __name__ == "__main__":
    main()
