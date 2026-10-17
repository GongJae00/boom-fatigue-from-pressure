"""Calibration budget: how many gauged runs the statics model needs.

data/draws.py draws the budget-curve sets for five strategies from one generator; only the spread draws (runs spread
as evenly as possible over 95, 180 and 278 kg) are evaluated here, and the other strategies stay in the generator so
that these draws remain the fixed-in-advance ones. For each spread draw of K = 1, 2, 5, 10 or 20 runs (K = 1: every pool
run once), the model fitted on the draw predicts every other run, and per (fc, m) the four-gauge damage ratio over
those runs is recorded. A size converges when its draws meet damage.ratio.converged in all four (fc, m) cells.
Run as `python -m calibration.budget`; writes results/calibration/budget_draws.csv.gz (per draw and (fc, m)) and
results/calibration/budget.csv (the smallest converging K and the median calibration minutes of its draws).
"""
from pathlib import Path

import numpy as np
import pandas as pd

from damage.miner import CELLS, measured_damage
from damage.ratio import calibrated_damage, converged, ratio
from data.draws import budget_draws
from data.study import WORKERS, load_study
from strain.inputs import map_inputs
from strain.map import make_design

RESULTS = Path(__file__).resolve().parents[1] / "results" / "calibration"


def spread_draws(payload, mode):
    """(K, runs) of the spread strategy, with the K = 1 singles that every strategy shares."""
    return [(K, runs) for strategy, K, runs in budget_draws(payload, mode) if strategy in ("single", "spread")]


def runs_to_converge(T):
    """(smallest K whose draws converge in all four (fc, m) cells, median calibration minutes of those draws)."""
    for K in sorted(T.calibration_runs.unique()):
        d = T[T.calibration_runs == K]
        if all(converged(d[(d.fc == fc) & (d.m == m)].ratio) for fc, m in CELLS):
            return K, d.calibration_minutes.median()
    return None, np.nan


def main():
    study = load_study(WORKERS)
    design = make_design(map_inputs(study.runs, "pressures_pose"), study.strain)
    measured = measured_damage(study.strain, WORKERS)
    draws = spread_draws(study.payload, study.mode)
    D_out = calibrated_damage(design, [runs for _, runs in draws], WORKERS)

    rows = []
    for d, ((K, runs), D_pred) in enumerate(zip(draws, D_out)):
        others = [i for i in range(len(study.runs)) if i not in runs]
        for fc, m in CELLS:
            rows.append(dict(draw=d, calibration_runs=K, calibration_minutes=study.minutes[list(runs)].sum(), fc=fc,
                             m=m, ratio=ratio(D_pred, measured, others, slice(None), fc, m)))
    T = pd.DataFrame(rows)
    T.to_csv(RESULTS / "budget_draws.csv.gz", index=False, compression={"method": "gzip", "mtime": 0})

    K, minutes = runs_to_converge(T)
    pd.DataFrame([dict(runs_to_converge=K, minutes_to_converge=minutes)]).to_csv(RESULTS / "budget.csv", index=False)
    print(T.groupby(["calibration_runs", "fc", "m"]).agg(
        median=("ratio", "median"), within_20pct=("ratio", lambda v: v.between(.8, 1.2).mean()),
        minutes=("calibration_minutes", "median")).round(3).to_string())
    print("converges at", K, "runs,", round(minutes, 1), "min")


if __name__ == "__main__":
    main()
