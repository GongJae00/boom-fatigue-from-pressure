"""Sensitivity of the sequence models' held-out damage ratios to the inclinometer low-pass (data.runs.boom_angle).

The models of the tables (sequence.models.TABLE_MODELS) are trained again, as in sequence.train, with the boom angles
low-passed at 1 Hz and with no low-pass, on the 278 kg fold, which carries the extrapolation result, and the 180 kg
fold, which holds run 6, three seeds each. They are scored as in sequence.score, beside the statics model (M0)
calibrated per seed and fold on the angles of the same cut-off. The 2 Hz scores of every reported result are
results/sequence/ratio.csv.

A fit is stored as MODEL_SETTING_sSEED_PFOLD, SETTING one of SETTINGS.

Run as `SEQUENCE_MODELS_DIR=... python -m sequence.cutoff train` on a CUDA GPU, then `... score`.
"""
import argparse

import pandas as pd

from damage.miner import measured_damage
from data.runs import cutoff_label
from data.study import WORKERS, held_out, load_study
from sequence.models import DIRECT, HEADS, MODELS, TABLE_MODELS, channel_fingerprint, channels
from sequence.score import RESULTS, score, statics_predictions
from sequence.train import SEEDS, STEPS, stored_record, train_jobs
from statics.model import statics_inputs, statics_model

SETTINGS = {"lowpass1Hz": 1.0, "nolowpass": None}  # stored-name suffix: the cut-off in Hz, None for no low-pass
FOLDS = (278, 180)


def train():
    for setting, cutoff in SETTINGS.items():
        train_jobs([(f"{name}_{setting}", seed, fold, MODELS[name], STEPS)
                    for fold in FOLDS for seed in SEEDS for name in TABLE_MODELS], cutoff)


def setting_rows(setting, cutoff):
    """The scores of the statics model and of every stored fit of one setting, as rows."""
    study = load_study(WORKERS, cutoff)
    D_meas = measured_damage(study.strain, WORKERS)
    statics = statics_model([statics_inputs(r.signals) for r in study.runs], study.strain)
    fingerprint = channel_fingerprint([channels(r) for r in study.runs])

    predictions = {("M0", seed, fold): statics_predictions(study, statics, fold, seed)
                   for fold in FOLDS for seed in SEEDS}
    for name in TABLE_MODELS:
        for fold in FOLDS:
            for seed in SEEDS:
                record = stored_record(f"{name}_{setting}", seed, fold, fingerprint)
                predictions[name, seed, fold] = {i: record[str(i)] for i in held_out(study.payload, fold)[1]}
    return [dict(angle_cutoff=cutoff_label(cutoff), model=name, seed=seed, fold=fold, **row)
            for (name, seed, fold), row in zip(predictions, score(study, D_meas, predictions))]


def score_settings():
    T = pd.DataFrame([row for setting, cutoff in SETTINGS.items() for row in setting_rows(setting, cutoff)])
    T.to_csv(RESULTS / "cutoff.csv", index=False)

    heavy = T[T.fold == 278]
    print(heavy[heavy.model.isin(HEADS)].groupby("angle_cutoff").all_m5.agg(["min", "max"]).round(2), "heads, 278 kg")
    print(heavy[heavy.model.isin(DIRECT)].groupby("angle_cutoff").all_m5.agg(["min", "max"]).round(2), "direct, 278 kg")
    oscillating = T[(T.fold == 180) & T.model.isin([m for m in HEADS if m != "lstm_head"])]
    print(oscillating.groupby("angle_cutoff").run6_all_m5.min().round(2), "run 6, heads other than the LSTM head")


def main():
    parser = argparse.ArgumentParser(description="Train or score the sequence models at other inclinometer cut-offs.")
    parser.add_argument("stage", choices=["train", "score"])
    {"train": train, "score": score_settings}[parser.parse_args().stage]()


if __name__ == "__main__":
    main()
