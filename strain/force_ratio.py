"""Where a held-out payload stands against the training runs: same-pose force, its envelope, cycles, pressure direction.

Section 3.2 needs three measures of how far 278 kg lies above the other payloads, and Sections 6.1 and 6.3 one measure
of where the statics head's coefficient input stands. The pose is the lift angle and the jib angle relative to the
lift boom, in the 5 x 10 degree bins of strain.physics.pose_bin.

force ratio      the net lift-cylinder force of each sample (physics.lift_force) over the median force of the 180 kg
                 samples in the same pose bin; 180 kg is the payload the pressure-scaling test scales (sequence/scaling.py).
                 A bin gives ratios only when the 180 kg runs hold at least REFERENCE_SAMPLES samples in it (about 1 s)
                 and their median force exceeds MIN_FORCE in magnitude, so that the reference is neither a passing
                 sample nor a near-zero divisor. Quantiles per payload, and for 278 kg per supply pressure (PS in the
                 run name), since its runs at 100-130 bar have no counterpart in the training step runs.
envelope         per held-out payload and quantity (net lift force and the four chamber pressures), the share of its
                 samples above the largest value the other payloads reach in the same pose bin, among bins where those
                 hold at least REFERENCE_SAMPLES samples; samples in other bins count as not covered.
cycles beyond    per held-out payload and gauge, the rainflow cycles (fc 5 Hz, damage.miner.cycles) whose stress range
                 exceeds every cycle of the other payloads' runs, and their share of the payload's measured damage.
pressure direction   p/|p| (the four chamber pressures over their vector norm, sequence.models.StaticsHead) of held-out
                 runs against training runs: the share of held-out samples with some component outside the training
                 min-max or the training 0.5-99.5 % range, and the 99th percentile of the distance to the nearest
                 training sample (a seeded draw of at most 400,000 training and 50,000 held-out samples). The sets are
                 each payload against the others, and run 6 and the other 180 kg runs against the runs without 180 kg.

Run as `python -m strain.force_ratio`; writes results/strain/force_ratio.csv, force_ratio_supply.csv,
same_pose_envelope.csv, cycles_beyond_training.csv and pressure_direction_coverage.csv.
"""
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

from damage.miner import EXPONENTS, cycles
from data.runs import GAUGE_NAMES, PRESSURES, RUN6, supply_pressure
from data.study import WORKERS, load_study
from strain.physics import lift_force, pose_bin

RESULTS = Path(__file__).resolve().parents[1] / "results" / "strain"
REFERENCE_PAYLOAD = 180  # kg, the payload the pressure-scaling sweep scales
REFERENCE_SAMPLES = 58
MIN_FORCE = 5e3  # N
QUANTILES = (0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95)
CYCLE_CUTOFF = 5  # Hz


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


def quantile_row(ratio):
    return dict(samples_compared=len(ratio), **{f"ratio_p{round(100 * q):02d}": np.quantile(ratio, q) for q in QUANTILES})


def force_ratio_by_supply(runs, held=278):
    """One row per supply pressure of the held-out payload's runs, against the same 180 kg reference."""
    rows = []
    for ps in sorted({supply_pressure(r.name) for r in runs if r.payload == held}):
        subset = [r for r in runs if r.payload == REFERENCE_PAYLOAD
                  or (r.payload == held and supply_pressure(r.name) == ps)]
        rows.append(dict(payload=held, supply_pressure=ps, runs=sum(r.payload == held for r in subset),
                         **quantile_row(same_pose_force_ratio(subset)[held])))
    return pd.DataFrame(rows)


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


def run_cycles(strain):
    """[gauge] -> (range [k], count [k]) arrays of one run at CYCLE_CUTOFF."""
    return [np.array(cycles(strain[:, g], CYCLE_CUTOFF)).reshape(-1, 2).T for g in range(strain.shape[1])]


def cycles_beyond_training(study):
    """One row per held-out payload and gauge (module docstring)."""
    with get_context("fork").Pool(WORKERS) as pool:
        per_run = pool.map(run_cycles, study.strain)
    payload = np.array([r.payload for r in study.runs])
    rows = []
    for held in sorted(set(payload)):
        for g, gauge in enumerate(GAUGE_NAMES):
            training_max = max(per_run[i][g][0].max() for i in np.flatnonzero(payload != held))
            stress_range, count = np.hstack([per_run[i][g] for i in np.flatnonzero(payload == held)])
            beyond = stress_range > training_max
            row = dict(payload=held, gauge=gauge, training_max_range_mpa=training_max, cycles_beyond=beyond.sum())
            for m in EXPONENTS:
                damage = count * stress_range ** m
                row[f"damage_share_m{m}"] = damage[beyond].sum() / damage.sum()
            rows.append(row)
    return pd.DataFrame(rows)


def pressure_direction(run):
    """[n, 4] chamber pressures over their vector norm."""
    p = np.column_stack([np.asarray(run.signals[c], float) for c in PRESSURES])
    return p / np.linalg.norm(p, axis=1, keepdims=True)


def direction_coverage(held, train, rng):
    """Coverage of the held-out pressure directions by the training ones (module docstring)."""
    T, H = np.vstack([pressure_direction(r) for r in train]), np.vstack([pressure_direction(r) for r in held])
    low, high = T.min(0), T.max(0)
    q_low, q_high = np.quantile(T, [0.005, 0.995], axis=0)
    tree = cKDTree(T[rng.choice(len(T), min(len(T), 400_000), replace=False)])
    distance, _ = tree.query(H[rng.choice(len(H), min(len(H), 50_000), replace=False)])
    return dict(held_samples=len(H), training_samples=len(T),
                outside_min_max=((H < low) | (H > high)).any(1).mean(),
                outside_q005_q995=((H < q_low) | (H > q_high)).any(1).mean(),
                nearest_distance_p99=np.quantile(distance, 0.99))


def coverage_table(runs):
    rng = np.random.default_rng(0)
    rows = []
    for P in sorted({r.payload for r in runs}):
        rows.append(dict(held=f"{P} kg", training="other payloads",
                         **direction_coverage([r for r in runs if r.payload == P],
                                              [r for r in runs if r.payload != P], rng)))
    others = [r for r in runs if r.payload != 180]
    run6 = [r for r in runs if r.name.startswith(RUN6)]
    rows.append(dict(held="run 6", training="other payloads", **direction_coverage(run6, others, rng)))
    rows.append(dict(held="180 kg without run 6", training="other payloads",
                     **direction_coverage([r for r in runs if r.payload == 180 and r not in run6], others, rng)))
    return pd.DataFrame(rows)


def main():
    study = load_study(WORKERS)
    runs = study.runs
    C = coverage_table(runs)
    C.to_csv(RESULTS / "pressure_direction_coverage.csv", index=False)
    print(C.round(4).to_string(index=False))

    rows = []
    for P, r in same_pose_force_ratio(runs).items():
        samples = sum(len(run.time_ns) for run in runs if run.payload == P)
        rows.append(dict(payload=P, reference_payload=REFERENCE_PAYLOAD, samples=samples, **quantile_row(r)))
    T = pd.DataFrame(rows)
    T.to_csv(RESULTS / "force_ratio.csv", index=False)
    print(T.round(3).to_string(index=False))

    S = force_ratio_by_supply(runs)
    S.to_csv(RESULTS / "force_ratio_supply.csv", index=False)
    print(S.round(3).to_string(index=False))

    E = same_pose_envelope(runs)
    E.to_csv(RESULTS / "same_pose_envelope.csv", index=False)
    print(E.round(4).to_string(index=False))

    B = cycles_beyond_training(study)
    B.to_csv(RESULTS / "cycles_beyond_training.csv", index=False)
    print(B.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
