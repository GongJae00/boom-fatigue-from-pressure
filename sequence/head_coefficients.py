"""The statics heads on run 6 and on the other 180 kg runs (post hoc): every head but the LSTM's over-predicts the
damage of run 6, and the 180 kg ratio without run 6 shows whether the over-prediction is that run's alone.

A statics head outputs coefficients G(t) [4 pressures x 4 gauges] and a pose term H(t) and forms the strain as
sum_i p_i / sd_i G_i(t) + H(t) (sequence.models.StaticsHead). For each head of the 180 kg fold and each seed, G and H
are averaged where the windows overlap and the strain is formed from them; its four-gauge m = 5 damage ratio at fc 5 Hz
is taken on run 6 (run6_ratio_stored) and over the fold's other 180 kg runs (others_ratio_stored). run6_ratio_stored is
the run6_all_m5 of sequence.score up to floating-point rounding, since there the strain is formed in float32 in each
window and then averaged.

Run as `SEQUENCE_MODELS_DIR=... python -m sequence.head_coefficients` on a CUDA GPU, with the training's deterministic
float32 kernels.
"""
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from damage.miner import CUTOFFS, damage_table, measured_damage
from data.study import WORKERS, load_study
from sequence.models import HEADS, MODELS, channel_fingerprint, channels
from sequence.networks import windowed
from sequence.train import SEEDS, deterministic_cuda, stored_state

RESULTS = Path(__file__).resolve().parents[1] / "results" / "sequence"
FOLD = 180
ROWS = sorted(HEADS, key=lambda head: head != "lstm_head")  # row order of the results: the LSTM head, then HEADS


def window_averaged_coefficients(model, inputs, device):
    """(pressures / sd [n, 4], G [n, 4, 4], H [n, 4]) of a run from its network inputs, in the model's standardised
    strain units: the coefficients and pose term of each window (StaticsHead.coefficients), averaged where windows
    overlap."""
    x = torch.tensor(inputs, dtype=torch.float32, device=device)
    k = model.context_channels

    def head_outputs(window):
        G, H = model.coefficients(window[..., :k])
        return torch.cat([G.reshape(*H.shape[:-1], 16), H], -1)

    with torch.no_grad():
        out = windowed(head_outputs, x, model.window)
    return inputs[:, k:], out[:, :16].reshape(-1, 4, 4), out[:, 16:]


def strain(model, pressures, G, H):
    standardised = (pressures[:, :, None] * G).sum(1) + H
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
    run6 = study.run6
    others = [i for i in np.flatnonzero(study.payload == FOLD) if i != run6]
    runs = [run6] + others
    D_meas = measured_damage(study.strain, WORKERS)
    pool = get_context("spawn").Pool(WORKERS)  # rainflow counting only; spawned, so no worker inherits CUDA

    rows = []
    for name in ROWS:
        for seed in SEEDS:
            model = MODELS[name]()
            model.load_state_dict(stored_state(name, seed, FOLD, fingerprint))
            model.eval()
            inputs = {i: model.inputs(run_channels[i]) for i in runs}
            model.to(device)
            coefficients = {i: window_averaged_coefficients(model, inputs[i], device) for i in runs}

            D = dict(zip(runs, pool.map(damage_table, [strain(model, *coefficients[i]) for i in runs])))
            rows.append(dict(model=name, seed=seed,
                             run6_ratio_stored=damage_ratio([D[run6]], [D_meas[run6]]),
                             others_ratio_stored=damage_ratio([D[i] for i in others], [D_meas[i] for i in others])))
            print(rows[-1], flush=True)
    pool.close()

    T = pd.DataFrame(rows)
    T.to_csv(RESULTS / "head_coefficients.csv", index=False)
    print(T.groupby("model", sort=False).median(numeric_only=True).drop(columns="seed").round(3).to_string())


if __name__ == "__main__":
    main()
