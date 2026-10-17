"""Where the measured damage lies: in a few runs, and in cycles larger than any of the other payloads' runs.

named runs       The share of a payload's four-gauge measured damage carried by named runs, per (fc, m): within 278 kg
                 the two largest step runs (largest_runs) and the step runs supplied at 100 bar or more, within 180 kg
                 run 6.
cycles beyond    Per held-out payload and gauge, the rainflow cycles at fc 5 Hz (damage.miner.cycles) whose stress range
training         exceeds every cycle of the other payloads' runs, and their share of the payload's measured damage.
"""
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import pandas as pd

from damage.miner import CELLS, CUTOFFS, EXPONENTS, cycles, measured_damage
from data.runs import GAUGE_NAMES, supply_pressure
from data.study import WORKERS, load_study

RESULTS = Path(__file__).resolve().parents[1] / "results" / "damage"
CYCLE_CUTOFF = 5  # Hz


def largest_runs(D_meas, mode):
    """The two step runs that carry the most four-gauge measured damage at fc 5 Hz, m = 5, largest first."""
    k, j = CUTOFFS.index(5), EXPONENTS.index(5)
    step = np.flatnonzero(mode == "step")
    return step[np.argsort(-D_meas[step][:, :, k, j].sum(1))[:2]]


def damage_share_table(D_meas, study):
    """Share of a payload's four-gauge measured damage carried by the named runs (module docstring), as rows."""
    payload, mode, names = study.payload, study.mode, [r.name for r in study.runs]
    supply = np.array([supply_pressure(name) for name in names])
    run6 = np.arange(len(names)) == study.run6
    largest = np.isin(np.arange(len(mode)), largest_runs(D_meas, mode))
    named = (("278 kg", "two largest step runs", payload == 278, largest),
             ("278 kg", "step runs at 100 bar or more", payload == 278, (mode == "step") & (supply >= 100)),
             ("180 kg", "run 6", payload == 180, run6))
    rows = []
    for payload_runs, runs_named, of_payload, selected in named:
        for fc, m in CELLS:
            k, j = CUTOFFS.index(fc), EXPONENTS.index(m)
            share = D_meas[of_payload & selected][..., k, j].sum() / D_meas[of_payload][..., k, j].sum()
            rows.append(dict(payload=payload_runs, runs=runs_named, count=int((of_payload & selected).sum()),
                             fc=fc, m=m, share=share))
    return rows


def run_cycles(strain):
    """[gauge] -> (range [k], count [k]) arrays of one run at CYCLE_CUTOFF."""
    return [np.array(cycles(strain[:, g], CYCLE_CUTOFF)).reshape(-1, 2).T for g in range(strain.shape[1])]


def cycles_beyond_training(study):
    """One row per held-out payload and gauge (module docstring)."""
    with get_context("fork").Pool(WORKERS) as pool:
        per_run = pool.map(run_cycles, study.strain)
    payload = study.payload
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


def main():
    study = load_study(WORKERS)
    shares = pd.DataFrame(damage_share_table(measured_damage(study.strain, WORKERS), study))
    shares.to_csv(RESULTS / "damage_share.csv", index=False)
    print(shares.round(4).to_string(index=False))

    beyond = cycles_beyond_training(study)
    beyond.to_csv(RESULTS / "cycles_beyond_training.csv", index=False)
    print(beyond.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
