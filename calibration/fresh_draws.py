"""Robustness of the calibration budget to the draw set.

The budget curve (calibration/budget.py) rests on one fixed-in-advance set of 30 spread draws per size K. Here two fresh
sets of 150 spread draws per K (data.draws.fresh_spread_draws, seeds FRESH_SEEDS) are scored the same way: M0 fitted on
each draw, damage ratio over all four gauges and the runs outside the draw, per (fc, m) cell. Per seed and K:
- the share of draws within +-20 % per cell, with its binomial standard error;
- whether the 150 draws meet the convergence criterion (damage.ratio.converged) in all four cells;
- the 30-draw pass rate: how often 30 draws picked at random from the 150 (20,000 picks, default_rng(0)) meet the
  criterion in all four cells, the chance that a fresh set the size of the fixed-in-advance one passes.
Run as `python -m calibration.fresh_draws`; writes results/calibration/fresh_draws.csv (per draw and cell) and
results/calibration/fresh_draws_summary.csv (per seed and K).
"""
from pathlib import Path

import numpy as np
import pandas as pd

from damage.miner import CELLS, measured_damage
from damage.ratio import calibrated_damage, converged, ratio
from data.draws import fresh_spread_draws
from data.study import WORKERS, load_study
from strain.inputs import map_inputs
from strain.map import make_design

RESULTS = Path(__file__).resolve().parents[1] / "results" / "calibration"
FRESH_SEEDS = (404, 505)
SIZES = (10, 15, 20, 25, 30)
DRAWS, PICKED, PICKS = 150, 30, 20_000


def pass_rate(ratios):
    """Share of PICKS random picks of PICKED draws from ratios [draw, cell] that converge in every cell."""
    rng = np.random.default_rng(0)
    picks = np.array([rng.choice(len(ratios), PICKED, replace=False) for _ in range(PICKS)])
    return np.mean(converged(ratios[picks], axis=1).all(1))


def main():
    study = load_study(WORKERS)
    design = make_design(map_inputs(study.runs, "pressures_pose"), study.strain)
    D_meas = measured_damage(study.strain, WORKERS)
    draws = [(seed, K, d, runs) for seed in FRESH_SEEDS for K in SIZES
             for d, runs in enumerate(fresh_spread_draws(study.payload, seed, K, DRAWS))]
    D_out = calibrated_damage(design, [runs for *_, runs in draws], WORKERS)

    rows = []
    for (seed, K, d, runs), D_pred in zip(draws, D_out):
        outside = [i for i in range(len(study.runs)) if i not in runs]
        for fc, m in CELLS:
            rows.append(dict(seed=seed, calibration_runs=K, draw=d, calibration_minutes=study.minutes[list(runs)].sum(),
                             fc=fc, m=m, ratio=ratio(D_pred, D_meas, outside, slice(None), fc, m)))
    T = pd.DataFrame(rows)
    T.to_csv(RESULTS / "fresh_draws.csv", index=False)

    summary = []
    for (seed, K), S in T.groupby(["seed", "calibration_runs"]):
        ratios = np.stack([S[(S.fc == fc) & (S.m == m)].sort_values("draw").ratio.values for fc, m in CELLS], 1)
        within = ((ratios >= 0.8) & (ratios <= 1.2)).mean(0)
        summary.append(dict(seed=seed, calibration_runs=K, calibration_minutes=S.calibration_minutes.median(),
                            converges=all(converged(ratios[:, c]) for c in range(len(CELLS))),
                            pass_rate_30=pass_rate(ratios),
                            **{f"median_fc{fc}_m{m}": np.median(ratios[:, c]) for c, (fc, m) in enumerate(CELLS)},
                            **{f"within_20pct_fc{fc}_m{m}": w for (fc, m), w in zip(CELLS, within)},
                            **{f"within_20pct_se_fc{fc}_m{m}": np.sqrt(w * (1 - w) / DRAWS)
                               for (fc, m), w in zip(CELLS, within)}))
    S = pd.DataFrame(summary)
    S.to_csv(RESULTS / "fresh_draws_summary.csv", index=False)
    print(S.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
