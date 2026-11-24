"""Training of the sequence models with one payload held out, one job per model, seed and fold.

Fold P (95, 180, 278): train on all runs of the other payloads and predict the runs of P. Eight runs of the training
pool are kept for checkpoint selection, drawn with default_rng([seed, P]) within each payload in proportion to its runs
in the pool; a payload with fewer than three runs in the pool (148 kg) gives none, so that it stays in training. The
others are the training runs, on which the model's statistics are taken. 10,000 AdamW steps (lr 1e-3, weight decay
1e-2), each on 64 windows whose runs are drawn in proportion to run length and whose starts are uniform
(default_rng([seed, P, 1])); loss: MSE of the standardised strain. Every 500 steps the validation MSE over the eight
runs; the best checkpoint is kept.

Run as `SEQUENCE_MODELS_DIR=... python -m sequence.train [MODEL SEED FOLD]` on a CUDA GPU; with no job given, every job
of MODELS, the 278 kg fold first. A job whose record is stored is skipped. Every run's inputs and standardised strain
stay on the device, the windows of a step are gathered there, and the validation and held-out runs are predicted there;
the kernels are deterministic and in full float32 (deterministic_cuda), so a job repeats exactly. A job writes, to
SEQUENCE_MODELS_DIR, MODEL_sSEED_PFOLD.npz (parameter count, history of step, seconds, training loss and validation
MSE, the validation runs, the channel fingerprint, the device, and the predicted strain of each held-out run keyed by
its run index) and MODEL_sSEED_PFOLD.pt (the state dict, the channel fingerprint and the device).
"""
import argparse
import os
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

from data.runs import INCLINOMETER_CUTOFF
from data.study import WORKERS, held_out, load_study
from sequence.models import MODELS, channel_fingerprint, channels
from sequence.networks import windowed

SEEDS = (20, 21, 22)
FOLDS = (95, 180, 278)
VALIDATION_RUNS = 8
STEPS, EVALUATE_EVERY, BATCH = 10_000, 500, 64
LEARNING_RATE, WEIGHT_DECAY = 1e-3, 1e-2


def deterministic_cuda():
    """Deterministic CUDA kernels in full float32 (TF32 off), for every stage that evaluates a model on the GPU; cuBLAS
    reads its workspace setting at its first call. Deterministic mode would also fill every new buffer before use, which
    only matters to a kernel that reads memory it has not written: retrained without the fill, the models of the 180 and
    278 kg folds reproduce every score of results/sequence/ratio.csv exactly, and the fill took a tenth to a third of
    each training step."""
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    torch.use_deterministic_algorithms(True)
    torch.utils.deterministic.fill_uninitialized_memory = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False


def models_dir():
    return Path(os.environ["SEQUENCE_MODELS_DIR"])


def fit_name(model, seed, fold):
    """MODEL_sSEED_PFOLD, the name of a trained model's stored files."""
    return f"{model}_s{seed}_P{fold}"


def stored_record(model, seed, fold, fingerprint):
    """The .npz record of a trained model, checked against the fingerprint of the channels it is scored on."""
    name = fit_name(model, seed, fold)
    record = np.load(models_dir() / f"{name}.npz")
    if str(record["channel_fingerprint"]) != fingerprint:
        raise ValueError(f"{name} was trained on other channels than the ones it is scored on")
    return record


def stored_state(model, seed, fold, fingerprint):
    """The state dict of a trained model, checked as stored_record."""
    name = fit_name(model, seed, fold)
    stored = torch.load(models_dir() / f"{name}.pt")
    if stored["channel_fingerprint"] != fingerprint:
        raise ValueError(f"{name} was trained on other channels than the ones it is scored on")
    return stored["state_dict"]


def validation_runs(pool, payload, seed, fold):
    """The runs of the training pool kept for checkpoint selection: VALIDATION_RUNS split over the payloads with at
    least three runs in the pool in proportion to their runs (largest remainder), each payload's share drawn without
    replacement with one default_rng([seed, fold])."""
    rng = np.random.default_rng([seed, fold])
    by_payload = {P: [i for i in pool if payload[i] == P] for P in sorted(set(payload[pool]))}
    eligible = {P: runs for P, runs in by_payload.items() if len(runs) >= 3}
    total = sum(len(runs) for runs in eligible.values())
    quota = {P: VALIDATION_RUNS * len(runs) / total for P, runs in eligible.items()}
    count = {P: int(q) for P, q in quota.items()}
    for P in sorted(quota, key=lambda P: count[P] - quota[P])[:VALIDATION_RUNS - sum(count.values())]:
        count[P] += 1
    return sorted(i for P, runs in eligible.items() for i in rng.choice(runs, count[P], replace=False).tolist())


def training_runs(payload, fold, seed):
    """(training runs, validation runs) of one fold and seed."""
    pool = held_out(payload, fold)[0]
    validation = validation_runs(pool, payload, seed, fold)
    return [i for i in pool if i not in validation], validation


def standardised_model(make_model, seed, fold, run_channels, run_strain, payload):
    """The untrained model make_model(), its initial weights drawn after torch.manual_seed(seed), with the statistics of
    its training runs; and every run's network inputs and standardised strain."""
    torch.manual_seed(seed)
    model = make_model()
    training, _ = training_runs(payload, fold, seed)
    model.standardise_on([run_channels[i] for i in training], [run_strain[i] for i in training])
    return model, [model.inputs(x) for x in run_channels], [model.standardised_strain(y) for y in run_strain]


def train(model, seed, fold, inputs, target, payload, device, steps):
    """Fit a standardised model on one fold on `device` for `steps` steps; returns the stored record (see the module
    docstring) and the best state dict."""
    held = held_out(payload, fold)[1]
    training, validation = training_runs(payload, fold, seed)
    rng = np.random.default_rng([seed, fold, 1])
    window = model.window
    lengths = np.array([len(inputs[i]) for i in training], float)
    run_lengths = np.array([len(x) for x in inputs])

    # Every run on the device, one after another: run i holds the rows first[i] to first[i] + len(inputs[i]).
    first = np.cumsum([0] + [len(x) for x in inputs[:-1]])
    all_inputs = torch.tensor(np.concatenate(inputs), dtype=torch.float32, device=device)
    all_target = torch.tensor(np.concatenate(target), dtype=torch.float32, device=device)
    run_inputs = [all_inputs[a:a + len(x)] for a, x in zip(first, inputs)]

    # The windows of every step, drawn before training in the order the steps use them: per step the 64 runs, then
    # each window's start. Stored as the window's first row in the device array, [step, window].
    window_rows = np.empty((steps, BATCH), dtype=np.int64)
    for step in range(steps):
        runs = rng.choice(training, BATCH, p=lengths / lengths.sum())
        window_rows[step] = first[runs] + rng.integers(0, run_lengths[runs] - window)
    window_rows = torch.from_numpy(window_rows).to(device)
    positions = torch.arange(window, device=device)

    model.to(device)
    optimiser = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    best, best_state, history, t0 = np.inf, None, [], time.time()
    for step in range(1, steps + 1):
        model.train()
        samples = window_rows[step - 1, :, None] + positions
        loss = nn.functional.mse_loss(model(all_inputs[samples]), all_target[samples])
        optimiser.zero_grad()
        loss.backward()
        optimiser.step()

        if step % EVALUATE_EVERY == 0:
            model.eval()
            validation_mse = np.mean([np.mean((windowed(model, run_inputs[i], window) - target[i]) ** 2)
                                      for i in validation])
            history.append((step, time.time() - t0, loss.item(), validation_mse))
            if validation_mse < best:
                best, best_state = validation_mse, {k: t.to("cpu", copy=True) for k, t in model.state_dict().items()}

    model.load_state_dict(best_state)
    model.eval()
    record = dict(parameters=sum(p.numel() for p in model.parameters()), history=np.array(history),
                  validation_runs=np.array(validation), device=device.type,
                  **{str(i): model.strain_from_inputs(run_inputs[i]).astype(np.float32) for i in held})
    return record, best_state


def train_jobs(jobs, cutoff=INCLINOMETER_CUTOFF):
    """Train every job (name, seed, fold, make_model, steps) whose record is not stored yet, one after another on the
    GPU, each stored under its name, on the boom angles low-passed at `cutoff` Hz (data.runs.boom_angle)."""
    device = torch.device("cuda")
    deterministic_cuda()
    study = load_study(WORKERS, cutoff)
    run_channels = [channels(r) for r in study.runs]
    # The strain is rounded to float32, as the channels are (sequence/models.py), before its statistics are taken.
    run_strain = [y.astype(np.float32).astype(float) for y in study.strain]
    fingerprint = channel_fingerprint(run_channels)
    models_dir().mkdir(parents=True, exist_ok=True)

    for name, seed, fold, make_model, steps in jobs:
        stored = fit_name(name, seed, fold)
        if (models_dir() / f"{stored}.npz").exists():
            continue
        t0 = time.time()
        model, inputs, target = standardised_model(make_model, seed, fold, run_channels, run_strain, study.payload)
        record, state = train(model, seed, fold, inputs, target, study.payload, device, steps)
        # The record marks a finished job, so it is written whole under a temporary name and moved into place once
        # both files are on disk: a run cut off while writing leaves no record, and the job is trained again.
        with open(models_dir() / f"{stored}.pt", "wb") as file:
            torch.save(dict(state_dict=state, channel_fingerprint=fingerprint, device=device.type), file)
            os.fsync(file.fileno())
        with open(models_dir() / f"{stored}.part.npz", "wb") as file:
            np.savez_compressed(file, **record, channel_fingerprint=fingerprint)
            os.fsync(file.fileno())
        os.replace(models_dir() / f"{stored}.part.npz", models_dir() / f"{stored}.npz")
        best = record["history"][np.argmin(record["history"][:, 3])]
        print(f"{time.strftime('%H:%M:%S')} {stored} [{device.type}]: {record['parameters']} parameters, best "
              f"validation MSE {best[3]:.4f} at step {best[0]:.0f}, {(time.time() - t0) / 60:.1f} min", flush=True)


def main():
    parser = argparse.ArgumentParser(description="Train the sequence models; every job when no job is given.")
    parser.add_argument("job", nargs="*", metavar="MODEL SEED FOLD")
    arguments = parser.parse_args()
    if arguments.job:
        name, seed, fold = arguments.job
        jobs = [(name, int(seed), int(fold))]
    else:
        # The 278 kg fold, which carries the extrapolation result, first; then the folds of the in-range comparison.
        jobs = [(name, seed, fold) for fold in (278, 95, 180) for seed in SEEDS for name in MODELS]
    train_jobs([(name, seed, fold, MODELS[name], STEPS) for name, seed, fold in jobs])


if __name__ == "__main__":
    main()
