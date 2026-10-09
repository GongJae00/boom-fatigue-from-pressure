# /// script
# requires-python = ">=3.12"
# dependencies = [
#     "chronos-forecasting==2.3.2",
#     "torch==2.14.1",
#     "numpy==2.5.3",
#     "pandas==3.0.6",
#     "scipy==1.18.1",
#     "rainflow==3.2.0",
# ]
# ///
"""Chronos-2 embeddings of the four chamber pressures: the frozen encoder of the `chronos2` models (sequence/models.py).

The four pressures of a run (float32, bar) are one four-variate series; the angles are not given to Chronos-2. The
series is cut into windows of 512 samples with stride 256, the last ending at the run's end, and each window is
embedded by `Chronos2Pipeline.embed`. Chronos-2 standardises each variate over its window (mean and sd, then arcsinh),
so the embedding does not change when the pressures are scaled. Kept per window: the 32 context-patch embeddings (16
samples each, 768 dimensions), averaged over the four variates. sequence.models.chronos2_embedding turns them into a
per-sample track.

Embedded: every run at s = 1 and every 180 kg run with its pressures scaled by each s of the pressure-scaling sweep
(sequence.scaling.SCALES), as sequence.scaling.scaled scales them. Each is written to
$SEQUENCE_MODELS_DIR/chronos2_embeddings/<key>.npz (window starts, patch embeddings [window, 32, 768]), where the key is
sequence.models.pressure_key, the SHA-256 of the run's float32 pressures [n, 4]. The script prints the largest change
of a scaled run's patch embeddings against s = 1, relative to their typical size: the invariance is exact in exact
arithmetic but not in the encoder's floating point.

The project's .venv does not hold chronos-forecasting, so the script runs in its own environment with the pins above
(the same numpy, pandas, scipy and torch as uv.lock), from the repository root, on the GPU:

    SEQUENCE_MODELS_DIR=... PYTHONPATH=. uv run --script sequence/chronos_embeddings.py
"""
import os
from pathlib import Path

import numpy as np
import torch
from chronos import Chronos2Pipeline

from data.runs import load_runs
from sequence.models import channels, pressure_key
from sequence.scaling import SCALES, scaled

MODEL, REVISION = "amazon/chronos-2", "29ec3766d36d6f73f0696f85560a422f50e8498c"
CONTEXT, STRIDE, PATCHES = 512, 256, 32


def window_embeddings(pipeline, pressures):
    """(window starts, patch embeddings [window, 32, 768]) of float32 pressures [n, 4]."""
    n = len(pressures)
    starts = list(range(0, n - CONTEXT + 1, STRIDE))
    if starts[-1] != n - CONTEXT:
        starts.append(n - CONTEXT)
    windows = np.stack([pressures[a:a + CONTEXT].T for a in starts])  # [window, variate, time]
    embeddings, _ = pipeline.embed(windows, batch_size=256, context_length=CONTEXT)
    # Each embedding is [variate, 32 context patches + [REG] + the masked output patch, 768].
    return np.array(starts), torch.stack([e[:, :PATCHES].mean(0) for e in embeddings]).float().numpy()


def main():
    out = Path(os.environ["SEQUENCE_MODELS_DIR"]) / "chronos2_embeddings"
    out.mkdir(parents=True, exist_ok=True)
    pipeline = Chronos2Pipeline.from_pretrained(MODEL, revision=REVISION, device_map="cuda")
    runs = load_runs()

    largest_change = 0.0
    for run in runs:
        x = channels(run)
        patches = {}
        for s in SCALES if run.payload == 180 else (1.0,):
            pressures = scaled(x, s)[:, :4].astype(np.float32)
            starts, patches[s] = window_embeddings(pipeline, pressures)
            np.savez(out / f"{pressure_key(pressures)}.npz", starts=starts, patches=patches[s])
        unscaled = patches[1.0]
        for p in patches.values():
            largest_change = max(largest_change, np.abs(p - unscaled).max() / np.abs(unscaled).mean())
        print(run.name, len(x), flush=True)
    print(f"largest change of a scaled run's embedding, relative to the mean |embedding|: {largest_change:.2e}")


if __name__ == "__main__":
    main()
