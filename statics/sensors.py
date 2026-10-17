"""Whether the statics model needs the boom angles: the four pressures alone against the statics inputs, on damage.

Each sensor set gets its own pool scaling and is calibrated on each of the 30 draws of 20 runs
(data.draws.twenty_run_draws) and scored on the 88 other runs, by the lift-boom damage ratio. It suffices when the 30
ratios meet the calibration criterion (statics.calibration.converged) at fc 5 Hz for both m.
"""
from pathlib import Path

import numpy as np
import pandas as pd

from damage.miner import CELLS, CUTOFFS, EXPONENTS, measured_damage
from damage.ratio import ratio
from data.draws import twenty_run_draws
from data.runs import LIFT_GAUGES, PRESSURES
from data.study import WORKERS, load_study
from statics.calibration import calibrated_damage, converged
from statics.model import statics_inputs, statics_model

RESULTS = Path(__file__).resolve().parents[1] / "results" / "statics"


def pressure_inputs(signals):
    """The four chamber pressures [n, 4] alone."""
    return np.c_[[signals[c] for c in PRESSURES]].T


SENSOR_SETS = {"pressures": pressure_inputs, "pressures_pose": statics_inputs}


def main():
    study = load_study(WORKERS)
    D_meas = measured_damage(study.strain, WORKERS)
    draws = twenty_run_draws(study.payload)

    rows = []
    for sensor_set, inputs in SENSOR_SETS.items():
        model = statics_model([inputs(r.signals) for r in study.runs], study.strain)
        D_out = calibrated_damage(model, draws, WORKERS)
        for calibration, D_pred in zip(draws, D_out):
            test = [i for i in range(len(study.runs)) if i not in calibration]
            for fc, m in CELLS:
                rows.append(dict(sensor_set=sensor_set, inputs=model.inputs[0].shape[1], fc=fc, m=m,
                                 ratio_lift_boom=ratio(D_pred, D_meas, test, LIFT_GAUGES, fc, m)))
    R = pd.DataFrame(rows)

    summary = []
    for sensor_set in SENSOR_SETS:
        e = R[R.sensor_set == sensor_set]
        row = dict(sensor_set=sensor_set, inputs=e.inputs.iloc[0])
        for fc in CUTOFFS:
            for m in EXPONENTS:
                v = e[(e.fc == fc) & (e.m == m)].ratio_lift_boom
                row[f"fc{fc}_m{m}_median"] = v.median()
                row[f"fc{fc}_m{m}_p05"] = v.quantile(.05)
                row[f"fc{fc}_m{m}_p95"] = v.quantile(.95)
                row[f"fc{fc}_m{m}_within_20pct"] = v.between(.8, 1.2).mean()
        row["converges"] = all(converged(e[(e.fc == 5) & (e.m == m)].ratio_lift_boom) for m in EXPONENTS)
        summary.append(row)
    T = pd.DataFrame(summary)
    T.to_csv(RESULTS / "sensors.csv", index=False)
    print(T.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
