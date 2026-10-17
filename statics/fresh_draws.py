"""Fresh calibration draws (post hoc): whether the calibration budget depends on the particular draw set.

The budget (statics/calibration.py) rests on one set of 30 spread draws per size K, fixed in advance. Here two fresh
sets of 150 spread draws per K (data.draws.fresh_spread_draws, seeds FRESH_SEEDS) are scored the same way: the statics
model calibrated on each draw, its damage ratio over the four gauges and the runs outside the draw, per (fc, m) cell.
Per seed and K:
- the share of draws within +-20 % per cell, with its binomial standard error;
- whether the 150 draws meet the criterion (statics.calibration.converged) in all four cells;
- the pass rate: how often a group of 30 calibrations picked at random from the 150 (20,000 picks, default_rng(0))
  meets the criterion in all four cells, the chance that a fresh group the size of the fixed one passes.
"""
from pathlib import Path

import numpy as np
import pandas as pd

from damage.miner import CELLS, measured_damage
from damage.ratio import ratio
from data.draws import fresh_spread_draws
from data.study import WORKERS, load_study
from statics.calibration import calibrated_damage, converged
from statics.model import statics_inputs, statics_model

RESULTS = Path(__file__).resolve().parents[1] / "results" / "statics"
FRESH_SEEDS = (404, 505)
SIZES = (10, 15, 20, 25, 30)
DRAWS, PICKED, PICKS = 150, 30, 20_000


def pass_rate(ratios):
    """Share of PICKS groups of PICKED draws, picked at random from ratios [draw, cell], that converge in every cell."""
    rng = np.random.default_rng(0)
    picks = np.array([rng.choice(len(ratios), PICKED, replace=False) for _ in range(PICKS)])
    return np.mean(converged(ratios[picks], axis=1).all(1))


def main():
    study = load_study(WORKERS)
    model = statics_model([statics_inputs(r.signals) for r in study.runs], study.strain)
    D_meas = measured_damage(study.strain, WORKERS)
    draws = [(seed, K, d, runs) for seed in FRESH_SEEDS for K in SIZES
             for d, runs in enumerate(fresh_spread_draws(study.payload, seed, K, DRAWS))]
    D_out = calibrated_damage(model, [runs for *_, runs in draws], WORKERS)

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
