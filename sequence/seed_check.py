"""Five-seed check (post hoc): the statics head and the magnitude-input control of every backbone, 278 kg held out,
seeds 20-24.

The tables report seeds 20-22, and the magnitude-input control (MagnitudeHead: the head with |p_i| added to its
network's context) only for the Transformer. Here the head and the control of each of the five backbones are trained
with seeds 20-24 on the 278 kg fold and scored as in sequence.score, with the statics model of each seed beside them.
The control is bounded as the head of its backbone, so only the LSTM pair is unbounded. The heads and the LSTM and
Transformer controls at seeds 20-22 are the models of sequence.train; the other fits are trained here.

Run as `SEQUENCE_MODELS_DIR=... python -m sequence.seed_check train` on a CUDA GPU, then `... score`.
"""
import argparse
from functools import partial

import pandas as pd

from damage.miner import measured_damage
from data.study import WORKERS, held_out, load_study
from sequence.models import MODELS, MagnitudeHead, channel_fingerprint, channels
from sequence.score import ALLOWANCE_BAND, RESULTS, score, statics_predictions
from sequence.train import SEEDS, STEPS, stored_record, train_jobs
from statics.model import statics_inputs, statics_model

FOLD = 278
CHECK_SEEDS = (*SEEDS, 23, 24)
# The rows of seed_check.csv: heads, then controls, each by the output form of the backbone's direct output.
PAPER_ORDER_HEADS = ["lstm_head", "relu_tcn_bounded_head", "transformer_bounded_head", "lti_ssm_bounded_head",
                     "mamba2_bounded_head"]
CONTROLS = ["lstm_magnitude_head", "relu_tcn_bounded_magnitude_head", "transformer_bounded_magnitude_head",
            "lti_ssm_bounded_magnitude_head", "mamba2_bounded_magnitude_head"]
CONSTRUCTORS = {
    **{name: MODELS[name]
       for name in [*PAPER_ORDER_HEADS, "lstm_magnitude_head", "transformer_bounded_magnitude_head"]},
    **{f"{backbone}_bounded_magnitude_head": partial(MagnitudeHead, backbone, bounded=True)
       for backbone in ("relu_tcn", "lti_ssm", "mamba2")},
}


def train_check():
    train_jobs([(name, seed, FOLD, CONSTRUCTORS[name], STEPS) for name in PAPER_ORDER_HEADS + CONTROLS
                for seed in CHECK_SEEDS])


def score_check():
    study = load_study(WORKERS)
    D_meas = measured_damage(study.strain, WORKERS)
    statics = statics_model([statics_inputs(r.signals) for r in study.runs], study.strain)
    fingerprint = channel_fingerprint([channels(r) for r in study.runs])
    held = held_out(study.payload, FOLD)[1]

    predictions = {("M0", seed, FOLD): statics_predictions(study, statics, FOLD, seed) for seed in CHECK_SEEDS}
    for name in PAPER_ORDER_HEADS + CONTROLS:
        for seed in CHECK_SEEDS:
            record = stored_record(name, seed, FOLD, fingerprint)
            predictions[name, seed, FOLD] = {i: record[str(i)] for i in held}
    T = pd.DataFrame([dict(model=name, seed=seed, **row)
                      for (name, seed, _), row in zip(predictions, score(study, D_meas, predictions))])
    T.to_csv(RESULTS / "seed_check.csv", index=False)
    in_band = T.all_m5.between(*ALLOWANCE_BAND)
    print(T.assign(in_band=in_band).groupby("model", sort=False)
          .agg(m5_min=("all_m5", "min"), m5_max=("all_m5", "max"), in_band=("in_band", "sum"),
               seeds=("seed", "size")).round(3).to_string())


def main():
    parser = argparse.ArgumentParser(description="Train or score the five-seed check at 278 kg.")
    parser.add_argument("stage", choices=["train", "score"])
    {"train": train_check, "score": score_check}[parser.parse_args().stage]()


if __name__ == "__main__":
    main()
