"""Pressure-scaling sweep: how each model of the 278 kg fold responds when only the pressures are scaled, p -> s p,
with the boom angles fixed.

Twelve 180 kg runs are drawn with default_rng(0) from the 180 kg runs that every seed trains on (none is a validation
run), so they lie inside every model's training range at s = 1. Run 6 is left out of the draw (post hoc): its 1.6 Hz
lift-pressure oscillation carried about half of the m = 5 damage of the twelve runs first drawn, so the damage gains
described that one run. P is the statics model's pressure term on the lift gauges, its 28 pressure x pose terms, with
the model calibrated on the fold's whole training pool, validation runs included. At s = SCALE, above 1.24, the median
same-pose lift force of 278 kg relative to 180 kg (data/force_ratio.py), against s = 1:
- strain gain g(s) = sum_runs <y_s - y_1, P> / ((s - 1) sum_runs <P, P>) on the lift gauges: 1 for an output whose
  response to the pressures scales like the statics model's pressure term, below 1 when the output stops growing with
  the pressures.
- damage gain: [D(y_s) / D(y_1)] / [D(statics_s) / D(statics_1)], D summed over the runs and lift gauges at fc 5 Hz,
  m = 3 and 5: 1 when the model's damage grows like the statics model's.
- LSTM: the share of top-layer hidden outputs with |h| > 0.9, where tanh saturates (non-overlapping windows).
- Transformer: the strain gains of its linear path and of its branches (networks.py), which sum to g.
For each direct output, the share of its 278 kg lift-boom deficit that the sweep explains is
(1 - damage gain at s = SCALE) / (1 - 278 kg lift ratio / the statics model's), per m, from seed medians of the stored
sweep and results/sequence/ratio.csv, on the reported sweep and on the first one, which allowed run 6.

Run as `SEQUENCE_MODELS_DIR=... python -m sequence.scaling --with-run6` (the twelve runs as first drawn, for the statics
model and the direct outputs), then without the flag, both after sequence.score.
"""
import argparse
from dataclasses import dataclass
from functools import partial
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from damage.miner import CUTOFFS, damage_table
from data.runs import INCLINOMETERS, LIFT_GAUGES, PRESSURES
from data.study import WORKERS, held_out, load_study
from sequence.models import DIRECT, MODELS, TABLE_MODELS, channel_fingerprint, channels
from sequence.networks import windowed
from sequence.train import SEEDS, stored_state, training_runs
from statics.model import statics_inputs, statics_model

RESULTS = Path(__file__).resolve().parents[1] / "results" / "sequence"
SCALE = 1.3
SCALES = (1.0, SCALE)
FOLD = 278
SWEEPS = {"reselected": "scaling.csv", "first, run 6 allowed": "scaling_with_run6.csv"}


@dataclass
class Sweep:
    runs: list  # the twelve 180 kg runs
    channels: dict  # run -> raw channels [n, 6]
    pressure_part: dict  # run -> P [n, lift gauges]
    statics_damage: dict  # (run, s) -> lift damage of the statics model at m = 3 and 5
    fingerprint: str  # of the channels of every run


def scaled(x, s):
    """Raw channels with the four pressures multiplied by s."""
    x = x.copy()
    x[:, :4] *= s
    return x


def sweep_runs(study, with_run6=False):
    """The twelve 180 kg runs of the sweep: drawn with default_rng(0) from the 180 kg runs that every seed of the
    278 kg fold trains on, run 6 excepted unless with_run6."""
    trained_by_every_seed = set.intersection(*[set(training_runs(study.payload, FOLD, seed)[0]) for seed in SEEDS])
    candidates = [i for i in np.flatnonzero(study.payload == 180)
                  if i in trained_by_every_seed and (with_run6 or i != study.run6)]
    return sorted(np.random.default_rng(0).choice(candidates, 12, replace=False).tolist())


def lift_damage(lift_strain):
    """(D at m = 3, D at m = 5) summed over the lift gauges at fc 5 Hz."""
    D = damage_table(lift_strain)
    return D[:, CUTOFFS.index(5), 0].sum(), D[:, CUTOFFS.index(5), 1].sum()


def strain_gain(y, sweep, s):
    """g(s) from the lift strain y[(run, s)]."""
    P = sweep.pressure_part
    response = sum((y[i, s] - y[i, 1.0]).ravel() @ P[i].ravel() for i in sweep.runs)
    return response / ((s - 1) * sum(P[i].ravel() @ P[i].ravel() for i in sweep.runs))


def damage_gains(D, sweep, s):
    """Damage gains at s from the lift damage D[(run, s)] of the model."""
    gains = {}
    for k, m in enumerate((3, 5)):
        model_growth = sum(D[i, s][k] for i in sweep.runs) / sum(D[i, 1.0][k] for i in sweep.runs)
        statics_growth = (sum(sweep.statics_damage[i, s][k] for i in sweep.runs)
                          / sum(sweep.statics_damage[i, 1.0][k] for i in sweep.runs))
        gains[f"damage_gain_m{m}"] = model_growth / statics_growth
    return gains


def sweep_rows(name, seed, y, sweep, extra=None):
    """One row per s; y[(run, s)] is the lift strain."""
    D = {k: lift_damage(v) for k, v in y.items()}
    rows = []
    for s in SCALES:
        row = dict(model=name, seed=seed, s=s)
        if s != 1.0:
            row["g"] = strain_gain(y, sweep, s)
        row.update(damage_gains(D, sweep, s))
        row.update((extra or {}).get(s, {}))
        rows.append(row)
    return rows


def model_sweep(sweep, spec):
    name, seed = spec
    torch.set_num_threads(1)
    model = MODELS[name]()
    model.load_state_dict(stored_state(name, seed, FOLD, sweep.fingerprint))
    model.eval()
    mean, sd = model.strain_mean.numpy(), model.strain_sd.numpy()

    y, linear, branches, saturated = {}, {}, {}, {}
    for s in SCALES:
        for i in sweep.runs:
            x = scaled(sweep.channels[i], s)
            if name == "transformer":
                # Formed from its two parts, so that the gains reported for the parts add up to g.
                parts = windowed(model.network.linear_path_and_branches,
                                 torch.tensor(model.inputs(x), dtype=torch.float32), model.window)
                linear[i, s] = (parts[:, :4] * sd + mean)[:, LIFT_GAUGES]
                branches[i, s] = (parts[:, 4:] * sd)[:, LIFT_GAUGES]
                y[i, s] = linear[i, s] + branches[i, s]
            else:
                y[i, s] = model.strain(x)[:, LIFT_GAUGES]
            if name == "lstm":
                inputs = model.inputs(x)
                starts = range(0, len(inputs) - model.window + 1, model.window)
                with torch.no_grad():
                    hidden = model.network.lstm(torch.tensor(np.stack([inputs[a:a + model.window] for a in starts]),
                                                             dtype=torch.float32))[0].numpy()
                saturated[i, s] = np.mean(np.abs(hidden) > 0.9)

    extra = {}
    if name == "transformer":
        extra = {s: dict(g_linear_path=strain_gain(linear, sweep, s), g_branches=strain_gain(branches, sweep, s))
                 for s in SCALES if s != 1.0}
    if name == "lstm":
        extra = {s: dict(lstm_saturated_share=np.mean([saturated[i, s] for i in sweep.runs])) for s in SCALES}
    return sweep_rows(name, seed, y, sweep, extra)


def deficit_explained(label="reselected"):
    """Per direct output: the seed-median damage gain at s = SCALE in the stored sweep against the 278 kg lift-boom
    ratio relative to the statics model's, per m."""
    T = pd.read_csv(RESULTS / SWEEPS[label])
    ratios = pd.read_csv(RESULTS / "ratio.csv")
    rows = []
    for name in DIRECT:
        row = dict(sweep=label, model=name)
        for m in (3, 5):
            gain = T[(T.model == name) & (T.s == SCALE)][f"damage_gain_m{m}"].median()
            fold = ratios[ratios.fold == FOLD]
            relative = fold[fold.model == name][f"lift_m{m}"].median() / fold[fold.model == "M0"][f"lift_m{m}"].median()
            row[f"damage_gain_m{m}"], row[f"relative_278_ratio_m{m}"] = gain, relative
            row[f"deficit_explained_m{m}"] = (1 - gain) / (1 - relative)
        rows.append(row)
    return pd.DataFrame(rows)


def main(with_run6=False):
    study = load_study(WORKERS)
    runs = sweep_runs(study, with_run6)
    run_channels = [channels(r) for r in study.runs]

    # The statics model of the 278 kg fold in the units of its raw inputs F: strain = F w + const.
    F = [statics_inputs(r.signals) for r in study.runs]
    F_all = np.vstack(F)
    beta, intercept = statics_model(F, study.strain).calibrate(held_out(study.payload, FOLD)[0])
    w = beta / F_all.std(0)[:, None]
    const = intercept - (F_all.mean(0) / F_all.std(0)) @ beta
    statics = {}
    for i in runs:
        for s in SCALES:
            signals = dict(zip(PRESSURES + INCLINOMETERS, scaled(run_channels[i], s).T))
            statics[i, s] = (statics_inputs(signals) @ w + const)[:, LIFT_GAUGES]
    sweep = Sweep(runs=runs, channels={i: run_channels[i] for i in runs},
                  pressure_part={i: (F[i][:, :28] @ w[:28])[:, LIFT_GAUGES] for i in runs},
                  statics_damage={k: lift_damage(v) for k, v in statics.items()},
                  fingerprint=channel_fingerprint(run_channels))

    rows = sweep_rows("M0", -1, statics, sweep)
    names = DIRECT if with_run6 else TABLE_MODELS
    with get_context("fork").Pool(WORKERS) as pool:
        for model_rows in pool.map(partial(model_sweep, sweep), [(name, seed) for name in names for seed in SEEDS]):
            rows += model_rows
    T = pd.DataFrame(rows)
    T.to_csv(RESULTS / SWEEPS["first, run 6 allowed" if with_run6 else "reselected"], index=False)
    print(T.groupby(["model", "s"], sort=False).median(numeric_only=True).drop(columns="seed").round(3).to_string())
    if not with_run6:
        deficit = pd.concat([deficit_explained(label) for label in SWEEPS])
        deficit.to_csv(RESULTS / "scaling_deficit.csv", index=False)
        print(deficit.round(3).to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--with-run6", action="store_true", help="draw the twelve runs with run 6 allowed")
    main(parser.parse_args().with_run6)
