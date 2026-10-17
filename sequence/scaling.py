"""Pressure-scaling sweep: how each model of the 278 kg fold responds when only the pressures are scaled, p -> s p,
with the boom angles fixed.

Twelve 180 kg runs, drawn with default_rng(0) from the 180 kg runs that every seed trains on (none is a validation
run), are inside every model's training range at s = 1. Run 6 is not drawn: its 1.6 Hz lift-pressure oscillation
would carry about half of the set's m = 5 damage, so the damage gains would describe that one run (sequence.ratio
reports it apart for the same reason). P (`pressure_part`) is the pressure part (its 28 pressure x pose terms) on the
lift gauges of M0 fitted on the fold's whole training pool, validation runs included. At s = 1.3, above 1.24, the median
same-pose lift force of 278 kg relative to 180 kg (strain/force_ratio.py), against s = 1:
- strain gain γ(s) (column `g`) = sum_runs <y_s - y_1, P> / ((s - 1) sum_runs <P, P>) on the lift gauges: 1 for an
  output whose response to the pressures scales like M0's pressure part, below 1 when the output stops growing with
  the pressures.
- damage gain: [D(y_s) / D(y_1)] / [D(M0_s) / D(M0_1)], D summed over the runs and lift gauges at fc 5 Hz, m = 3 and 5:
  1 when the model's damage grows like M0's.
- Transformer, with and without LayerNorm: the strain gains of its linear path and of its branches (networks.py),
  which sum to g.
- LSTM: the share of top-layer hidden outputs with |h| > 0.9, where tanh saturates (non-overlapping windows).
For each of the five direct backbones, the share of the 278 kg lift-boom deficit that the sweep explains is
(1 - damage gain at s = 1.3) / (1 - 278 kg lift ratio / M0's), per m, from seed medians of the stored sweep and
results/sequence/ratio.csv, on the reported sweep and on the first one (run 6 allowed).
With --with-run6 the twelve runs are drawn as fixed before the sweep was run, with run 6 allowed (it is drawn), for
M0 and the five direct backbones; the ranking threshold rho >= 0.7 was set on that set (sequence.table reports both).
Run as `SEQUENCE_MODELS_DIR=... python -m sequence.scaling --with-run6`, then `python -m sequence.scaling`, both after
`sequence.ratio` on the same models: the first writes results/sequence/scaling_with_run6.csv, the second
results/sequence/scaling.csv and, from both sweeps, results/sequence/scaling_deficit.csv.
"""
import argparse
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from damage.miner import CUTOFFS, damage_table
from data.runs import INCLINOMETERS, LIFT_GAUGES, PRESSURES, RUN6
from data.study import WORKERS, load_study
from sequence.models import MODELS, channel_fingerprint, channels
from sequence.networks import windowed
from sequence.table import DIRECT_BACKBONES
from sequence.train import SEEDS, stored_state, training_runs
from strain.inputs import map_inputs, pressure_pose
from strain.map import fit, make_design

RESULTS = Path(__file__).resolve().parents[1] / "results" / "sequence"
SCALES = (1.0, 1.3)
FOLD = 278
runs = run_channels = pressure_part = D_m0 = fingerprint = None  # read by the forked pool workers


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
                  if i in trained_by_every_seed and (with_run6 or not study.runs[i].name.startswith(RUN6))]
    return sorted(np.random.default_rng(0).choice(candidates, 12, replace=False).tolist())


def m0_inputs(x):
    return pressure_pose({c: x[:, k] for k, c in enumerate(PRESSURES + INCLINOMETERS)}, PRESSURES)


def lift_damage(lift_strain):
    """(D at m = 3, D at m = 5) summed over the lift gauges at fc 5 Hz."""
    D = damage_table(lift_strain)
    return D[:, CUTOFFS.index(5), 0].sum(), D[:, CUTOFFS.index(5), 1].sum()


def scaling_gain(y, pressure_part, s):
    """g(s) from the lift strain y[(run, s)] and the pressure part per run."""
    response = sum((y[i, s] - y[i, 1.0]).ravel() @ pressure_part[i].ravel() for i in runs)
    return response / ((s - 1) * sum(pressure_part[i].ravel() @ pressure_part[i].ravel() for i in runs))


def damage_gains(D, s):
    """Damage gains at s from the lift damage D[(run, s)] of the model."""
    gains = {}
    for k, m in enumerate((3, 5)):
        model_growth = sum(D[i, s][k] for i in runs) / sum(D[i, 1.0][k] for i in runs)
        m0_growth = sum(D_m0[i, s][k] for i in runs) / sum(D_m0[i, 1.0][k] for i in runs)
        gains[f"damage_gain_m{m}"] = model_growth / m0_growth
    return gains


def sweep_rows(name, seed, y, extra=None):
    """One row per s; y[(run, s)] is the lift strain."""
    D = {k: lift_damage(v) for k, v in y.items()}
    rows = []
    for s in SCALES:
        row = dict(model=name, seed=seed, s=s)
        if s != 1.0:
            row["g"] = scaling_gain(y, pressure_part, s)
        row.update(damage_gains(D, s))
        row.update((extra or {}).get(s, {}))
        rows.append(row)
    return rows


def model_sweep(spec):
    name, seed = spec
    torch.set_num_threads(1)
    model = MODELS[name]()
    model.load_state_dict(stored_state(f"{name}_s{seed}_P{FOLD}", fingerprint))
    model.eval()
    mean, sd = model.strain_mean.numpy(), model.strain_sd.numpy()

    y, linear, branches, saturated = {}, {}, {}, {}
    for s in SCALES:
        for i in runs:
            x = scaled(run_channels[i], s)
            if name in ("transformer", "transformer_no_layernorm"):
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
    if name in ("transformer", "transformer_no_layernorm"):
        extra = {s: dict(g_linear_path=scaling_gain(linear, pressure_part, s),
                         g_branches=scaling_gain(branches, pressure_part, s))
                 for s in SCALES if s != 1.0}
    if name == "lstm":
        extra = {s: dict(lstm_saturated_share=np.mean([saturated[i, s] for i in runs])) for s in SCALES}
    return sweep_rows(name, seed, y, extra)


SWEEPS = {"reselected": "scaling.csv", "first, run 6 allowed": "scaling_with_run6.csv"}


def deficit_explained(sweep="reselected"):
    """Per direct backbone: the seed-median damage gain at s = 1.3 in the stored sweep against the 278 kg lift-boom
    ratio relative to M0's, per m."""
    T = pd.read_csv(RESULTS / SWEEPS[sweep])
    ratios = pd.read_csv(RESULTS / "ratio.csv")
    rows = []
    for name in DIRECT_BACKBONES:
        row = dict(sweep=sweep, model=name)
        for m in (3, 5):
            gain = T[(T.model == name) & (T.s == 1.3)][f"damage_gain_m{m}"].median()
            fold = ratios[ratios.fold == FOLD]
            relative = fold[fold.model == name][f"lift_m{m}"].median() / fold[fold.model == "M0"][f"lift_m{m}"].median()
            row[f"damage_gain_m{m}"], row[f"relative_278_ratio_m{m}"] = gain, relative
            row[f"deficit_explained_m{m}"] = (1 - gain) / (1 - relative)
        rows.append(row)
    return pd.DataFrame(rows)


def write_deficit():
    deficit = pd.concat([deficit_explained(sweep) for sweep in SWEEPS])
    deficit.to_csv(RESULTS / "scaling_deficit.csv", index=False)
    print(deficit.round(3).to_string(index=False))


def main(with_run6=False):
    global runs, run_channels, pressure_part, D_m0, fingerprint
    study = load_study(WORKERS)
    runs = sweep_runs(study, with_run6)
    run_channels = [channels(r) for r in study.runs]
    fingerprint = channel_fingerprint(run_channels)

    # M0 of the 278 kg fold in the units of its raw inputs F: strain = F w + const.
    F = map_inputs(study.runs, "pressures_pose")
    F_all = np.vstack(F)
    beta, intercept = fit(make_design(F, study.strain), np.flatnonzero(study.payload != FOLD).tolist())
    w = beta / F_all.std(0)[:, None]
    const = intercept - (F_all.mean(0) / F_all.std(0)) @ beta
    pressure_part = {i: (F[i][:, :28] @ w[:28])[:, LIFT_GAUGES] for i in runs}
    m0 = {(i, s): (m0_inputs(scaled(run_channels[i], s)) @ w + const)[:, LIFT_GAUGES] for i in runs for s in SCALES}
    D_m0 = {k: lift_damage(v) for k, v in m0.items()}

    rows = sweep_rows("M0", -1, m0)
    names = DIRECT_BACKBONES if with_run6 else MODELS
    with get_context("fork").Pool(WORKERS) as pool:
        for model_rows in pool.map(model_sweep, [(name, seed) for name in names for seed in SEEDS]):
            rows += model_rows
    T = pd.DataFrame(rows)
    T.to_csv(RESULTS / ("scaling_with_run6.csv" if with_run6 else "scaling.csv"), index=False)
    print(T.groupby(["model", "s"], sort=False).median(numeric_only=True).drop(columns="seed").round(3).to_string())
    if not with_run6:
        write_deficit()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--with-run6", action="store_true", help="draw the twelve runs with run 6 allowed")
    main(parser.parse_args().with_run6)
