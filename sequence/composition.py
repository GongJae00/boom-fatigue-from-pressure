"""Where the input of the statics head's network stands: the pressure composition p/|p| of held-out runs against the
training runs.

The composition is the four chamber pressures over their vector norm (sequence.models.StaticsHead.context). Per set of
held-out samples: the share with some component outside the training min-max or outside the training 0.5-99.5 % range,
and the 99th percentile of the distance to the nearest training sample (a seeded draw of at most 400,000 training and
50,000 held-out samples). The sets are each payload against the others, and run 6 and the other 180 kg runs against
the runs of the other payloads.
"""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

from data.runs import PRESSURES
from data.study import WORKERS, load_study

RESULTS = Path(__file__).resolve().parents[1] / "results" / "sequence"


def pressure_composition(run):
    """[n, 4] chamber pressures over their vector norm."""
    p = np.column_stack([np.asarray(run.signals[c], float) for c in PRESSURES])
    return p / np.linalg.norm(p, axis=1, keepdims=True)


def composition_coverage(held, training, rng):
    """Coverage of the held-out pressure compositions by the training ones (module docstring)."""
    T = np.vstack([pressure_composition(r) for r in training])
    H = np.vstack([pressure_composition(r) for r in held])
    low, high = T.min(0), T.max(0)
    q_low, q_high = np.quantile(T, [0.005, 0.995], axis=0)
    tree = cKDTree(T[rng.choice(len(T), min(len(T), 400_000), replace=False)])
    distance, _ = tree.query(H[rng.choice(len(H), min(len(H), 50_000), replace=False)])
    return dict(held_samples=len(H), training_samples=len(T),
                outside_min_max=((H < low) | (H > high)).any(1).mean(),
                outside_q005_q995=((H < q_low) | (H > q_high)).any(1).mean(),
                nearest_distance_p99=np.quantile(distance, 0.99))


def coverage_table(study):
    rng = np.random.default_rng(0)
    runs, payload = study.runs, study.payload
    rows = []
    for P in sorted(set(payload)):
        rows.append(dict(held=f"{P} kg", training="other payloads",
                         **composition_coverage([r for r in runs if r.payload == P],
                                                [r for r in runs if r.payload != P], rng)))
    others = [r for r in runs if r.payload != 180]
    rows.append(dict(held="run 6", training="other payloads",
                     **composition_coverage([runs[study.run6]], others, rng)))
    rows.append(dict(held="180 kg without run 6", training="other payloads",
                     **composition_coverage([runs[i] for i in np.flatnonzero(payload == 180) if i != study.run6],
                                            others, rng)))
    return pd.DataFrame(rows)


def main():
    coverage = coverage_table(load_study(WORKERS))
    coverage.to_csv(RESULTS / "pressure_composition_coverage.csv", index=False)
    print(coverage.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
