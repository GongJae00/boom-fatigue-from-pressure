"""Five-seed check of the statics heads and of the magnitude-input control on every backbone, 278 kg held out, post hoc.

The tables report seeds 20-22, and the magnitude-input control (MagnitudeHead: the head with |p_i| added to the gains'
context) only for the Transformer and the LSTM. Here the head and the control of each of the five backbones are
trained with seeds 20-24 on the 278 kg fold and scored as sequence.ratio, with M0 of each seed beside them. The
control is bounded as the head of its backbone, so only the LSTM pair is unbounded. The heads and the Transformer and
LSTM controls at seeds 20-22 are the reported models; the ReLU TCN, LTI SSM and Mamba-2 controls and seeds 23 and 24
are added here, seeds 23 and 24 because the LSTM control's verdict changed between trainings.

Run as `SEQUENCE_MODELS_DIR=... python -m sequence.seed_check train` on a CUDA GPU (a job whose record exists is
skipped), then `SEQUENCE_MODELS_DIR=... python -m sequence.seed_check score`; writes results/sequence/seed_check.csv,
one row per model and seed, and prints per model the four-gauge m = 5 ratio range and the seeds in ALLOWANCE_BAND.
"""
import argparse
from functools import partial
from multiprocessing import get_context

import numpy as np
import pandas as pd
import torch

from damage.miner import measured_damage
from data.runs import RUN6
from data.study import WORKERS, load_study
from sequence.models import MODELS, MagnitudeHead, channel_fingerprint, channels
from sequence.ratio import RESULTS, fold_row, m0_predictions, prediction_damage, training_supply_runs
from sequence.table import ALLOWANCE_BAND
from sequence.train import SEEDS, deterministic_cuda, fold_runs, job, models_dir, stored_record
from strain.inputs import map_inputs
from strain.map import make_design

FOLD = 278
CHECK_SEEDS = (*SEEDS, 23, 24)
HEADS = ["lstm_head", "relu_tcn_bounded_head", "transformer_bounded_head", "lti_ssm_bounded_head",
         "mamba2_bounded_head"]  # the paper's order
CONTROLS = ["lstm_magnitude_head", "relu_tcn_bounded_magnitude_head", "transformer_bounded_magnitude_head",
            "lti_ssm_bounded_magnitude_head", "mamba2_bounded_magnitude_head"]
CONSTRUCTORS = {
    **{name: MODELS[name] for name in HEADS + ["lstm_magnitude_head", "transformer_bounded_magnitude_head"]},
    **{f"{b}_bounded_magnitude_head": partial(MagnitudeHead, b, bounded=True)
       for b in ("relu_tcn", "lti_ssm", "mamba2")},
}


def train_all():
    device = torch.device("cuda")
    deterministic_cuda()
    study = load_study(WORKERS)
    # As sequence.train: the strain rounded to float32, as the channels are, before its statistics are taken.
    run_channels = [channels(r) for r in study.runs]
    run_strain = [y.astype(np.float32).astype(float) for y in study.strain]
    fingerprint = channel_fingerprint(run_channels)
    models_dir().mkdir(parents=True, exist_ok=True)
    jobs = [(name, seed) for name in HEADS + CONTROLS for seed in CHECK_SEEDS
            if not (models_dir() / f"{name}_s{seed}_P{FOLD}.npz").exists()]
    for name, seed in jobs:
        print(job(name, seed, FOLD, study, run_channels, run_strain, fingerprint, device, CONSTRUCTORS[name]),
              flush=True)


def score():
    study = load_study(WORKERS)
    D_meas = measured_damage(study.strain, WORKERS)
    run6 = next(i for i, r in enumerate(study.runs) if r.name.startswith(RUN6))
    design = make_design(map_inputs(study.runs, "pressures_pose"), study.strain)
    fingerprint = channel_fingerprint([channels(r) for r in study.runs])
    runs = fold_runs(study.payload, FOLD)[1]

    predictions = {("M0", seed): m0_predictions(study, design, FOLD, seed) for seed in CHECK_SEEDS}
    for name in HEADS + CONTROLS:
        for seed in CHECK_SEEDS:
            stored = stored_record(f"{name}_s{seed}_P{FOLD}", fingerprint)
            predictions[name, seed] = {i: stored[str(i)] for i in runs}
    held = [(fit, i) for fit in predictions for i in runs]
    with get_context("fork").Pool(WORKERS) as pool:
        damage = pool.map(prediction_damage, [predictions[fit][i] for fit, i in held])
    D_pred = {fit: np.full(D_meas.shape, np.nan) for fit in predictions}
    for (fit, i), D in zip(held, damage):
        D_pred[fit][i] = D

    supply_runs = training_supply_runs(study, runs)
    T = pd.DataFrame([dict(model=name, seed=seed, **fold_row(study, D_meas, predicted, D_pred[name, seed], runs,
                                                             run6, supply_runs))
                      for (name, seed), predicted in predictions.items()])
    T.to_csv(RESULTS / "seed_check.csv", index=False)
    in_band = T.all_m5.between(*ALLOWANCE_BAND)
    print(T.assign(in_band=in_band).groupby("model", sort=False)
          .agg(m5_min=("all_m5", "min"), m5_max=("all_m5", "max"), in_band=("in_band", "sum"),
               seeds=("seed", "size")).round(3).to_string())


def main():
    parser = argparse.ArgumentParser(description="Train or score the five-seed check at 278 kg.")
    parser.add_argument("stage", choices=["train", "score"])
    {"train": train_all, "score": score}[parser.parse_args().stage]()


if __name__ == "__main__":
    main()
