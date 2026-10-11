"""Training of the sequence models under held-out payload, one job per model, seed and fold.

Fold P (95, 180, 278): train on all runs of the other payloads and predict the runs of P. The 95 and 180 kg folds give
the in-range accuracy (the in-range gate of sequence.table) and the 180 kg fold run 6; the 278 kg fold gives the
extrapolation. Eight runs of the training pool are kept for checkpoint selection, drawn with default_rng([seed, P])
within each payload in proportion to its runs in the pool; a payload with fewer than three runs in the pool (148 kg)
gives none, so that it stays in training. The others are the training runs, on which the model's statistics are taken. 10,000 AdamW steps
(lr 1e-3, weight decay 1e-2), each on 64 windows whose runs are drawn in proportion to run length and whose starts are
uniform (default_rng([seed, key, 1])); loss: MSE of the standardised strain. Every 500 steps the validation MSE over
the eight runs; the best checkpoint is kept.

Run as `SEQUENCE_MODELS_DIR=... python -m sequence.train [MODEL SEED FOLD]` on a CUDA GPU; with no job given, every
job of MODELS one after another, the 278 kg fold first, and a job whose record exists is skipped, so a run from
scratch starts from an empty directory. Every run's inputs and standardised strain stay on the device, the windows of
a step are gathered there, and the validation and held-out runs are predicted there; the kernels are deterministic
and in full float32 (deterministic_cuda), so a job repeats exactly. SEQUENCE_MODELS_DIR, the model directory, is
required by every sequence stage. Writes
MODEL_sSEED_PFOLD.npz there (parameter count, history of step, seconds, training loss and validation MSE, the
validation runs, the channel fingerprint, the device, and the predicted strain of each held-out run keyed by its run
index) and MODEL_sSEED_PFOLD.pt (the state dict, the channel fingerprint and the device).
"""
import argparse
import os
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

from damage.ratio import held_out
from data.study import WORKERS, load_study
from sequence.models import MODELS, channel_fingerprint, channels
from sequence.networks import windowed

SEEDS = (20, 21, 22)
FOLDS = (95, 180, 278)
VALIDATION_RUNS = 8
STEPS, EVALUATE_EVERY, BATCH = 10_000, 500, 64
LEARNING_RATE, WEIGHT_DECAY = 1e-3, 1e-2


def deterministic_cuda():
    """Deterministic CUDA kernels in full float32 (TF32 off), for every stage that evaluates a model on the GPU; cuBLAS
    reads its workspace setting at its first call."""
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False


def models_dir():
    return Path(os.environ["SEQUENCE_MODELS_DIR"])


def stored_record(name, fingerprint):
    """The .npz record of a trained model, checked against the fingerprint of the channels it is scored on."""
    record = np.load(models_dir() / f"{name}.npz")
    if str(record["channel_fingerprint"]) != fingerprint:
        raise ValueError(f"{name} was trained on other channels than the ones it is scored on")
    return record


def stored_state(name, fingerprint):
    """The state dict of a trained model, checked as stored_record."""
    stored = torch.load(models_dir() / f"{name}.pt")
    if stored["channel_fingerprint"] != fingerprint:
        raise ValueError(f"{name} was trained on other channels than the ones it is scored on")
    return stored["state_dict"]


def fold_runs(payload, fold):
    """(training pool, held-out runs, key of the validation draw) of one fold."""
    return *held_out(payload, fold), fold


def validation_runs(pool, payload, seed, key):
    """The runs of the training pool kept for checkpoint selection: VALIDATION_RUNS split over the payloads with at
    least three runs in the pool in proportion to their runs (largest remainder), each payload's share drawn without
    replacement with one default_rng([seed, key])."""
    rng = np.random.default_rng([seed, key])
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
    pool, _, key = fold_runs(payload, fold)
    validation = validation_runs(pool, payload, seed, key)
    return [i for i in pool if i not in validation], validation


def standardised_model(make_model, seed, fold, run_channels, run_strain, payload):
    """The untrained model make_model(), its initial weights drawn after torch.manual_seed(seed), with the statistics of
    its training runs; and every run's network inputs and standardised strain."""
    torch.manual_seed(seed)
    model = make_model()
    training, _ = training_runs(payload, fold, seed)
    model.standardise_on([run_channels[i] for i in training], [run_strain[i] for i in training])
    return model, [model.inputs(x) for x in run_channels], [model.standardised_strain(y) for y in run_strain]


def train(model, seed, fold, inputs, target, payload, device, steps=STEPS):
    """Fit a standardised model on one fold on `device` for `steps` steps (another number only in sequence.sensitivity);
    returns the stored record (see the module docstring) and the best state dict."""
    _, held, key = fold_runs(payload, fold)
    training, validation = training_runs(payload, fold, seed)
    rng = np.random.default_rng([seed, key, 1])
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


def job(model_name, seed, fold, study, run_channels, run_strain, fingerprint, device, make_model=None, steps=STEPS):
    """Train MODELS[model_name], or make_model() stored under model_name, on one seed and fold."""
    name = f"{model_name}_s{seed}_P{fold}"
    t0 = time.time()
    model, inputs, target = standardised_model(make_model or MODELS[model_name], seed, fold, run_channels, run_strain,
                                               study.payload)
    record, state = train(model, seed, fold, inputs, target, study.payload, device, steps)
    np.savez_compressed(models_dir() / f"{name}.npz", **record, channel_fingerprint=fingerprint)
    torch.save(dict(state_dict=state, channel_fingerprint=fingerprint, device=device.type), models_dir() / f"{name}.pt")
    best = record["history"][np.argmin(record["history"][:, 3])]
    return (f"{time.strftime('%H:%M:%S')} {name} [{device.type}]: {record['parameters']} parameters, best validation "
            f"MSE {best[3]:.4f} at step {best[0]:.0f}, {(time.time() - t0) / 60:.1f} min")


def main():
    parser = argparse.ArgumentParser(description="Train the sequence models; every job when no job is given.")
    parser.add_argument("job", nargs="*", metavar="MODEL SEED FOLD")
    arguments = parser.parse_args()
    device = torch.device("cuda")
    deterministic_cuda()

    study = load_study(WORKERS)
    # The strain is rounded to float32, as the channels are (sequence/models.py), before its statistics are taken.
    run_channels = [channels(r) for r in study.runs]
    run_strain = [y.astype(np.float32).astype(float) for y in study.strain]
    fingerprint = channel_fingerprint(run_channels)
    models_dir().mkdir(parents=True, exist_ok=True)

    if arguments.job:
        model_name, seed, fold = arguments.job
        jobs = [(model_name, int(seed), int(fold))]
    else:
        # The 278 kg fold, which carries the extrapolation result, first; then the folds of the in-range comparison.
        jobs = [(m, s, f) for f in (FOLDS[-1], *FOLDS[:-1]) for s in SEEDS for m in MODELS
                if not (models_dir() / f"{m}_s{s}_P{f}.npz").exists()]
    for model_name, seed, fold in jobs:
        print(job(model_name, seed, fold, study, run_channels, run_strain, fingerprint, device), flush=True)


if __name__ == "__main__":
    main()
