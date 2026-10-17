"""Sensitivity of the sequence-model results to training length and width, the 278 kg payload held out.

Variants of the direct outputs and statics heads (sequence.models.DIRECT, HEADS), each with one setting changed:
- `_steps30k`: 30,000 training steps instead of 10,000. The windows of the first 10,000 steps are those of the reported
  run, so the run continues the reported one and its checkpoint is the best of a superset of the reported checkpoints.
- `_width128`: twice the width at 10,000 steps: 128 LSTM units per direction, 128 channels elsewhere, with the
  Transformer's feed-forward 256 and the LTI SSM and Mamba-2 mixers' inner width 256.
The direct outputs get both variants on the three folds; the statics heads get 30,000 steps on the 278 kg fold only,
so the in-range gate does not apply to them. `_width128_steps30k`, both changes at once on the 278 kg fold, is post
hoc: it checks the wide fits, whose best checkpoints came at the end of their 10,000 steps, with longer training.

Scored as in sequence.score, per model, seed and fold, with the step of the best checkpoint. The summary per model, as
sequence.table: the in-range gate against the statics model's rows of results/sequence/ratio.csv, the 278 kg
four-gauge ratio at m = 3 and 5 (mean, min, max), the reported model's m = 5 range beside it, and the verdict fixed
before any variant was trained: `under-predicts` when every seed's m = 5 ratio lies below ALLOWANCE_BAND, `recovers`
when every seed at both m lies in ALLOWANCE_BAND, `partial` otherwise.

Run as `SEQUENCE_MODELS_DIR=... python -m sequence.sensitivity train` on a CUDA GPU, then `... score` after
sequence.score.
"""
import argparse
from collections import namedtuple
from functools import partial

import numpy as np
import pandas as pd

from damage.miner import measured_damage
from data.study import WORKERS, held_out, load_study
from sequence.models import DIRECT, HEADS, MODELS, Direct, channel_fingerprint, channels
from sequence.score import ALLOWANCE_BAND, GATE_MARGIN, RESULTS, score
from sequence.train import FOLDS, SEEDS, STEPS, stored_record, train_jobs

LONG_STEPS, WIDE = 30_000, 128
Variant = namedtuple("Variant", "reported setting make_model steps folds")

# In the order they are trained; `setting` is the variant column of the results.
VARIANTS = {
    **{f"{m}_steps30k": Variant(m, "steps30k", MODELS[m], LONG_STEPS, FOLDS) for m in DIRECT},
    **{f"{m}_width128": Variant(m, "width128", partial(Direct, m, width=WIDE), STEPS, FOLDS) for m in DIRECT},
    **{f"{m}_steps30k": Variant(m, "steps30k", MODELS[m], LONG_STEPS, (278,)) for m in HEADS},
    **{f"{m}_width128_steps30k": Variant(m, "width128_steps30k", partial(Direct, m, width=WIDE), LONG_STEPS, (278,))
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


def train_variants():
    # Within each variant, the 278 kg fold first, as in sequence.train.
    train_jobs([(name, seed, fold, variant.make_model, variant.steps) for name, variant in VARIANTS.items()
                for fold in sorted(variant.folds, key=lambda f: f != 278) for seed in SEEDS])


def score_variants():
    study = load_study(WORKERS)
    D_meas = measured_damage(study.strain, WORKERS)
    fingerprint = channel_fingerprint([channels(r) for r in study.runs])

    records = {(name, seed, fold): stored_record(name, seed, fold, fingerprint)
               for name, variant in VARIANTS.items() for fold in variant.folds for seed in SEEDS}
    predictions = {fit: {i: record[str(i)] for i in held_out(study.payload, fit[2])[1]}
                   for fit, record in records.items()}
    rows = []
    for (name, seed, fold), row in zip(records, score(study, D_meas, predictions)):
        variant, history = VARIANTS[name], records[name, seed, fold]["history"]
        rows.append(dict(model=name, reported=variant.reported, variant=variant.setting, steps=variant.steps, seed=seed,
                         fold=fold, best_step=int(history[np.argmin(history[:, 3]), 0]), **row))
    T = pd.DataFrame(rows)
    T.to_csv(RESULTS / "sensitivity.csv", index=False)
    S = summary(T, pd.read_csv(RESULTS / "ratio.csv"))
    S.to_csv(RESULTS / "sensitivity_table.csv", index=False)
    print(S.round(3).to_string(index=False))


def summary(T, ratio):
    """Per variant model: the in-range gate (direct outputs only), the 278 kg ratios, the reported model's m = 5 range,
    the median best-checkpoint step on the 278 kg fold, and the verdict."""
    threshold = (ratio[(ratio.model == "M0") & ratio.fold.isin([95, 180])].groupby("fold").R2_lift.median()
                 - GATE_MARGIN)
    rows = []
    for name, fits in T.groupby("model", sort=False):
        heavy, reported = fits[fits.fold == 278], fits.reported.iloc[0]
        base = ratio[(ratio.model == reported) & (ratio.fold == 278)].all_m5
        row = dict(model=name, reported=reported, variant=fits.variant.iloc[0], steps=fits.steps.iloc[0])
        if {95, 180} <= set(fits.fold):
            gate = fits[fits.fold.isin([95, 180])].groupby("fold").R2_lift.median()
            row.update(R2_lift_95=gate[95], R2_lift_180=gate[180], in_range_gate=bool((gate >= threshold).all()))
        for m in (3, 5):
            statistics = heavy[f"all_m{m}"].agg(["mean", "min", "max"])
            row.update({f"ratio_278kg_m{m}_{s}": value for s, value in statistics.items()})
        row.update(reported_m5_min=base.min(), reported_m5_max=base.max(), best_step_median=heavy.best_step.median(),
                   verdict=verdict(heavy.all_m3, heavy.all_m5))
        rows.append(row)
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(description="Train or score the sensitivity variants of the sequence models.")
    parser.add_argument("stage", choices=["train", "score"])
    {"train": train_variants, "score": score_variants}[parser.parse_args().stage]()


if __name__ == "__main__":
    main()
