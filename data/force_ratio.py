"""How far each payload lies above the others at the same pose: the same-pose force ratio and envelope.

The pose is the lift angle and the jib angle relative to the lift boom, in the 5 x 10 degree bins of
data.crane.pose_bin.

force ratio   The net lift-cylinder force of each sample (data.crane.lift_force) over the median force of the 180 kg
              samples in the same pose bin; 180 kg is the payload the pressure-scaling sweep scales
              (sequence/scaling.py). A bin gives ratios only when the 180 kg runs hold at least REFERENCE_SAMPLES
              samples in it (about 1 s) and their median force exceeds MIN_FORCE in magnitude, so that the reference is
              neither a passing sample nor a near-zero divisor. Quantiles per payload.
envelope      Per held-out payload and quantity (net lift force and the four chamber pressures), the share of its
              samples above the largest value the other payloads reach in the same pose bin, among bins where those
              hold at least REFERENCE_SAMPLES samples; samples in other bins count as not covered.
"""
from pathlib import Path

import numpy as np
import pandas as pd

from data.crane import lift_force, pose_bin
from data.runs import PRESSURES
from data.study import WORKERS, load_study

RESULTS = Path(__file__).resolve().parents[1] / "results" / "data"
REFERENCE_PAYLOAD = 180  # kg
REFERENCE_SAMPLES = 58
MIN_FORCE = 5e3  # N
QUANTILES = (0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95)


def same_pose_force_ratio(runs):
    """{payload: ratio [samples in reference bins]} of each sample's net lift force to the 180 kg median in its bin."""
    payload = np.concatenate([np.full(len(r.time_ns), r.payload) for r in runs])
    force = np.concatenate([lift_force(r.signals) for r in runs])
    pose = np.concatenate([pose_bin(r.signals) for r in runs])

    is_reference = payload == REFERENCE_PAYLOAD
    reference = pd.Series(force[is_reference]).groupby(pose[is_reference]).agg(["median", "size"])
    reference = reference[(reference["size"] >= REFERENCE_SAMPLES) & (reference["median"].abs() > MIN_FORCE)]["median"]

    covered = np.isin(pose, reference.index)
    return {P: force[covered & (payload == P)] / reference.loc[pose[covered & (payload == P)]].values
            for P in sorted(set(payload))}


def same_pose_envelope(runs):
    """One row per held-out payload and quantity (module docstring)."""
    payload = np.concatenate([np.full(len(r.time_ns), r.payload) for r in runs])
    pose = np.concatenate([pose_bin(r.signals) for r in runs])
    quantities = {"net lift force": np.concatenate([lift_force(r.signals) for r in runs]),
                  **{p: np.concatenate([r.signals[p] for r in runs]) for p in PRESSURES}}
    rows = []
    for held in sorted(set(payload)):
        training, test = payload != held, payload == held
        for name, x in quantities.items():
            envelope = pd.Series(x[training]).groupby(pose[training]).agg(["max", "size"])
            envelope = envelope[envelope["size"] >= REFERENCE_SAMPLES]["max"]
            covered = test & np.isin(pose, envelope.index)
            above = x[covered] > envelope.loc[pose[covered]].values
            rows.append(dict(payload=held, quantity=name, samples=test.sum(),
                             not_covered=1 - covered.sum() / test.sum(), above_max=above.sum() / test.sum()))
    return pd.DataFrame(rows)


def main():
    runs = load_study(WORKERS).runs
    rows = []
    for P, ratio in same_pose_force_ratio(runs).items():
        rows.append(dict(payload=P, reference_payload=REFERENCE_PAYLOAD,
                         samples=sum(len(run.time_ns) for run in runs if run.payload == P),
                         samples_compared=len(ratio),
                         **{f"ratio_p{round(100 * q):02d}": np.quantile(ratio, q) for q in QUANTILES}))
    T = pd.DataFrame(rows)
    T.to_csv(RESULTS / "force_ratio.csv", index=False)
    print(T.round(3).to_string(index=False))

    E = same_pose_envelope(runs)
    E.to_csv(RESULTS / "same_pose_envelope.csv", index=False)
    print(E.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
