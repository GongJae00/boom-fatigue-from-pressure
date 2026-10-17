"""The coefficients the statics heads output on run 6, where every head but the LSTM's over-predicts (post hoc).

A statics head outputs gains G(t) [4 pressures x 4 gauges] and a pose term H(t) and forms the strain as
sum_i p_i / sd_i G_i(t) + H(t) (sequence.models.StaticsHead). On run 6, the 1.6 Hz oscillation of the 180 kg fold,
every head but the LSTM's over-predicts the four-gauge m = 5 damage. For each head of the 180 kg fold and each seed
this records, on run 6 and on the fold's other 180 kg runs:

  rod_pressure    the largest |PB1| / sd of the lift cylinder's rod-side pressure, sd over the model's training runs
                  (the head's pressure input), on run 6 and over every other run of the study
  ratio_stored    the four-gauge m = 5 damage ratio at fc 5 Hz of the head as trained, the run6_all_m5 of sequence.ratio
                  up to the order of float32 operations (here the bound is applied per window before averaging)
  ratio_clipped   the same with G and H clipped, sample by sample, to the 0.5-99.5 % range they take on the other
                  180 kg runs: a post hoc diagnostic of how the ratio moves when the coefficients are held to their
                  ordinary range, not a test of the cause

The clipping uses the held-out 180 kg runs themselves, so it is a diagnosis, not a method: a post hoc analysis.

    SEQUENCE_MODELS_DIR=... python -m sequence.head_coefficients

writes results/sequence/head_coefficients.csv. Runs on a CUDA GPU with the training's deterministic float32 kernels.
"""
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from damage.miner import CUTOFFS, damage_table, measured_damage
from data.runs import PRESSURES, RUN6
from data.study import WORKERS, load_study
from sequence.models import MODELS, channel_fingerprint, channels
from sequence.networks import windowed
from sequence.train import SEEDS, deterministic_cuda, stored_state

RESULTS = Path(__file__).resolve().parents[1] / "results" / "sequence"
HEADS = ["lstm_head", "transformer_bounded_head", "mamba2_bounded_head", "lti_ssm_bounded_head", "relu_tcn_bounded_head"]
FOLD = 180
ROD_PRESSURE = PRESSURES.index("PB1[bar]")


def coefficients(model, inputs, device):
    """(pressures / sd [n, 4], gains [n, 4, 4], pose term [n, 4]) of a run from its network inputs, in the model's
    standardised strain units; the gains are bounded per window as in StaticsHead.forward before windows are averaged."""
    x = torch.tensor(inputs, dtype=torch.float32, device=device)
    k = model.context_channels

    def head_outputs(window):
        out = model.network(window[..., :k])
        if model.bounded:
            gains = model.gain_centre + model.gain_scale * torch.tanh(out[..., :16].reshape(*out.shape[:-1], 4, 4))
            out = torch.cat([gains.reshape(*out.shape[:-1], 16), out[..., 16:]], -1)
        return out

    with torch.no_grad():
        out = windowed(head_outputs, x, model.window)
    return inputs[:, k:], out[:, :16].reshape(-1, 4, 4), out[:, 16:]


def strain(model, pressures, gains, pose_term):
    standardised = (pressures[:, :, None] * gains).sum(1) + pose_term
    return standardised * model.strain_sd.cpu().numpy() + model.strain_mean.cpu().numpy()


def damage_ratio(D_pred, D_meas):
    """Four-gauge m = 5 ratio at fc 5 Hz, summed over the listed runs' damage tables [gauge, fc, m]."""
    k = CUTOFFS.index(5)
    return sum(D[:, k, 1].sum() for D in D_pred) / sum(D[:, k, 1].sum() for D in D_meas)


def main():
    device = torch.device("cuda")
    deterministic_cuda()
    study = load_study(WORKERS)
    run_channels = [channels(r) for r in study.runs]
    fingerprint = channel_fingerprint(run_channels)
    run6 = next(i for i, r in enumerate(study.runs) if r.name.startswith(RUN6))
    others = [i for i in np.flatnonzero(study.payload == FOLD) if i != run6]
    D_meas = measured_damage(study.strain, WORKERS)
    pool = get_context("spawn").Pool(WORKERS)  # rainflow counting only; spawned, so no worker inherits CUDA

    rows = []
    for name in HEADS:
        for seed in SEEDS:
            model = MODELS[name]()
            model.load_state_dict(stored_state(f"{name}_s{seed}_P{FOLD}", fingerprint))
            model.eval()
            inputs = {i: model.inputs(run_channels[i]) for i in [run6] + others}
            model.to(device)
            coef = {i: coefficients(model, inputs[i], device) for i in [run6] + others}

            G_others = np.concatenate([coef[i][1] for i in others])
            H_others = np.concatenate([coef[i][2] for i in others])
            G_low, G_high = np.quantile(G_others, [0.005, 0.995], axis=0)
            H_low, H_high = np.quantile(H_others, [0.005, 0.995], axis=0)

            def clipped(p, G, H):
                return p, np.clip(G, G_low, G_high), np.clip(H, H_low, H_high)

            runs = [run6] + others
            strains = [strain(model, *coef[i]) for i in runs] + [strain(model, *clipped(*coef[i])) for i in runs]
            D = pool.map(damage_table, strains)
            D_stored, D_clipped = dict(zip(runs, D[:len(runs)])), dict(zip(runs, D[len(runs):]))

            rod_pressure = [np.abs(x[:, ROD_PRESSURE]).max() / model.pressure_sd[ROD_PRESSURE].item() for x in run_channels]
            rows.append(dict(
                model=name, seed=seed,
                run6_rod_pressure=rod_pressure[run6],
                others_rod_pressure=max(v for i, v in enumerate(rod_pressure) if i != run6),
                run6_ratio_stored=damage_ratio([D_stored[run6]], [D_meas[run6]]),
                run6_ratio_clipped=damage_ratio([D_clipped[run6]], [D_meas[run6]]),
                others_ratio_stored=damage_ratio([D_stored[i] for i in others], [D_meas[i] for i in others]),
                others_ratio_clipped=damage_ratio([D_clipped[i] for i in others], [D_meas[i] for i in others])))
            print(rows[-1], flush=True)
    pool.close()

    T = pd.DataFrame(rows)
    T.to_csv(RESULTS / "head_coefficients.csv", index=False)
    print(T.groupby("model", sort=False).median(numeric_only=True).drop(columns="seed").round(3).to_string())


if __name__ == "__main__":
    main()
