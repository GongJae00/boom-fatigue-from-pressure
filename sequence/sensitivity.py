"""Sensitivity of the sequence-model results to training length and width, the 278 kg payload held out.

Two variants of the models of the backbone table (sequence/table.py), each with one setting changed:
- `_steps30k`: 30,000 training steps instead of 10,000. The windows of the first 10,000 steps are those of the reported
  run, so the run continues the reported one and its checkpoint is the best of a superset of the reported checkpoints.
- `_width128`: twice the width at 10,000 steps: 128 channels, with the Transformer's feed-forward 256, the Mamba-2 and
  LTI SSM mixers' inner width 256, and 128 LSTM units per direction.
The direct models of the five backbones get both variants on the three folds; their statics heads get 30,000 steps on
the 278 kg fold only, so the in-range gate does not apply to them. `_width128_steps30k`, both changes at once on the
278 kg fold, is post hoc: it checks the wide fits, whose best checkpoints came at the end of their 10,000 steps, with
longer training.

Scored as sequence.ratio, per model, seed and fold, with the step of the best checkpoint. The summary per model, as
sequence.table: the in-range gate against M0's rows of results/sequence/ratio.csv, the 278 kg four-gauge ratio at
m = 3 and 5 (mean, min, max), the reported model's m = 5 range beside it, and the verdict fixed before any variant
was trained: `under-predicts` when every seed's m = 5 ratio lies below ALLOWANCE_BAND, `recovers` when every seed
at both m lies in ALLOWANCE_BAND, `partial` otherwise.

Run as `SEQUENCE_MODELS_DIR=... python -m sequence.sensitivity train` on a CUDA GPU (a job whose record exists is
skipped), then `SEQUENCE_MODELS_DIR=... python -m sequence.sensitivity score`; writes results/sequence/sensitivity.csv,
results/sequence/sensitivity_table.csv and results/sequence/sensitivity_shift.csv: per variant, direct models and heads
apart, how the 278 kg m = 5 ratio moves from the reported model of the same seed.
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
from sequence.models import MODELS, Direct, channel_fingerprint, channels
from sequence.ratio import RESULTS, fold_row, prediction_damage, training_supply_runs
from sequence.table import ALLOWANCE_BAND, GATE_MARGIN
from sequence.train import FOLDS, SEEDS, STEPS, deterministic_cuda, fold_runs, job, models_dir, stored_record

DIRECT = ["transformer", "lstm", "mamba2", "lti_ssm", "relu_tcn"]
HEADS = ["transformer_bounded_head", "lstm_head", "mamba2_bounded_head", "lti_ssm_bounded_head",
         "relu_tcn_bounded_head"]
LONG_STEPS, WIDE = 30_000, 128

# name: (reported model, variant, constructor, training steps, folds), in the order they are trained
VARIANTS = {
    **{f"{m}_steps30k": (m, "steps30k", MODELS[m], LONG_STEPS, FOLDS) for m in DIRECT},
    **{f"{m}_width128": (m, "width128", partial(Direct, m, width=WIDE), STEPS, FOLDS) for m in DIRECT},
    **{f"{m}_steps30k": (m, "steps30k", MODELS[m], LONG_STEPS, (278,)) for m in HEADS},
    **{f"{m}_width128_steps30k": (m, "width128_steps30k", partial(Direct, m, width=WIDE), LONG_STEPS, (278,))
       for m in DIRECT},
}


def verdict(m3, m5):
    """The verdict, fixed before the variants were trained, from the seeds' 278 kg four-gauge ratios at m = 3 and
    m = 5."""
    if all(r < ALLOWANCE_BAND[0] for r in m5):
        return "under-predicts"
    if all(ALLOWANCE_BAND[0] <= r <= ALLOWANCE_BAND[1] for r in [*m3, *m5]):
        return "recovers"
    return "partial"


def train_all():
    device = torch.device("cuda")
    deterministic_cuda()
    study = load_study(WORKERS)
    run_channels = [channels(r) for r in study.runs]
    run_strain = [y.astype(np.float32).astype(float) for y in study.strain]
    fingerprint = channel_fingerprint(run_channels)
    models_dir().mkdir(parents=True, exist_ok=True)
    # Within each variant, the 278 kg fold first, as in sequence.train.
    jobs = [(name, s, f) for name, (*_, folds) in VARIANTS.items() for f in sorted(folds, key=lambda f: f != 278)
            for s in SEEDS if not (models_dir() / f"{name}_s{s}_P{f}.npz").exists()]
    for name, seed, fold in jobs:
        _, _, make_model, steps, _ = VARIANTS[name]
        print(job(name, seed, fold, study, run_channels, run_strain, fingerprint, device, make_model, steps),
              flush=True)


def score():
    study = load_study(WORKERS)
    D_meas = measured_damage(study.strain, WORKERS)
    run6 = next(i for i, r in enumerate(study.runs) if r.name.startswith(RUN6))
    fingerprint = channel_fingerprint([channels(r) for r in study.runs])

    fits = [(name, seed, fold) for name, (*_, folds) in VARIANTS.items() for fold in folds for seed in SEEDS]
    records = {fit: stored_record(f"{fit[0]}_s{fit[1]}_P{fit[2]}", fingerprint) for fit in fits}
    held = [(fit, i) for fit in fits for i in fold_runs(study.payload, fit[2])[1]]
    with get_context("fork").Pool(WORKERS) as pool:
        damage = pool.map(prediction_damage, [records[fit][str(i)] for fit, i in held])
    D_pred = {fit: np.full(D_meas.shape, np.nan) for fit in fits}
    for (fit, i), D in zip(held, damage):
        D_pred[fit][i] = D

    rows = []
    for name, seed, fold in fits:
        reported, variant, _, steps, _ = VARIANTS[name]
        record, runs = records[name, seed, fold], fold_runs(study.payload, fold)[1]
        history = record["history"]
        rows.append(dict(model=name, reported=reported, variant=variant, steps=steps, seed=seed, fold=fold,
                         best_step=int(history[np.argmin(history[:, 3]), 0]),
                         **fold_row(study, D_meas, {i: record[str(i)] for i in runs}, D_pred[name, seed, fold], runs,
                                    run6, training_supply_runs(study, runs))))
    T = pd.DataFrame(rows)
    T.to_csv(RESULTS / "sensitivity.csv", index=False)
    ratio = pd.read_csv(RESULTS / "ratio.csv")
    S = summary(T, ratio)
    S.to_csv(RESULTS / "sensitivity_table.csv", index=False)
    print(S.round(3).to_string(index=False))
    shift_table(T, ratio).to_csv(RESULTS / "sensitivity_shift.csv", index=False)


def summary(T, ratio):
    """Per variant model: the in-range gate (direct models only), the 278 kg ratios, the reported model's m = 5 range,
    the median best-checkpoint step on the 278 kg fold, and the verdict."""
    m0 = ratio[(ratio.model == "M0") & ratio.fold.isin([95, 180])].groupby("fold").R2_lift.median() - GATE_MARGIN
    rows = []
    for name, fits in T.groupby("model", sort=False):
        heavy, reported = fits[fits.fold == 278], fits.reported.iloc[0]
        base = ratio[(ratio.model == reported) & (ratio.fold == 278)].all_m5
        row = dict(model=name, reported=reported, variant=fits.variant.iloc[0], steps=fits.steps.iloc[0])
        if {95, 180} <= set(fits.fold):
            gate = fits[fits.fold.isin([95, 180])].groupby("fold").R2_lift.median()
            row.update(R2_lift_95=gate[95], R2_lift_180=gate[180], in_range_gate=bool((gate >= m0).all()))
        for m in (3, 5):
            statistics = heavy[f"all_m{m}"].agg(["mean", "min", "max"])
            row.update({f"ratio_278kg_m{m}_{s}": value for s, value in statistics.items()})
        row.update(reported_m5_min=base.min(), reported_m5_max=base.max(), best_step_median=heavy.best_step.median(),
                   verdict=verdict(heavy.all_m3, heavy.all_m5))
        rows.append(row)
    return pd.DataFrame(rows)


def shift_table(T, ratio):
    """Per variant, direct models and heads apart: how the 278 kg four-gauge m = 5 ratio moves from the reported model
    of the same seed, as the number of seeds it rises in and the mean change."""
    heavy = T[T.fold == 278]
    reported = ratio[ratio.fold == 278].set_index(["model", "seed"]).all_m5
    heavy = heavy.assign(head=heavy.reported.isin(HEADS),
                         shift=heavy.all_m5.to_numpy() - reported.loc[list(zip(heavy.reported, heavy.seed))].to_numpy())
    return heavy.groupby(["variant", "head"], sort=False).agg(
        seeds=("shift", "size"), raised=("shift", lambda change: int((change > 0).sum())),
        mean_shift=("shift", "mean")).reset_index()


def main():
    parser = argparse.ArgumentParser(description="Train or score the sensitivity variants of the sequence models.")
    parser.add_argument("stage", choices=["train", "score"])
    {"train": train_all, "score": score}[parser.parse_args().stage]()


if __name__ == "__main__":
    main()
