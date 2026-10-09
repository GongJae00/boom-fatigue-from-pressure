"""Whether the map needs the boom angles: the four pressures with and without them (strain/inputs.py), on damage.

Each sensor set gets its own pool scaling and a statics model fitted on each of the 30 ninety-minute draws and
evaluated on the 88 other runs. Criterion: the lift-boom damage ratio over the 30 draws converges at fc 5 Hz for both
m. Run as `python -m strain.sensors`; writes results/strain/sensors.csv.
"""
from pathlib import Path

import pandas as pd

from damage.miner import CELLS, CUTOFFS, EXPONENTS, measured_damage
from damage.ratio import calibrated_damage, converged, ratio
from data.draws import ninety_minute_draws
from data.runs import LIFT_GAUGES
from data.study import WORKERS, load_study
from strain.inputs import SENSOR_SETS, map_inputs
from strain.map import make_design

RESULTS = Path(__file__).resolve().parents[1] / "results" / "strain"


def main():
    study = load_study(WORKERS)
    D_meas = measured_damage(study.strain, WORKERS)
    draws = ninety_minute_draws(study.payload, study.mode)

    rows = []
    for sensor_set in SENSOR_SETS:
        design = make_design(map_inputs(study.runs, sensor_set), study.strain)
        D_out = calibrated_damage(design, [calibration for _, calibration in draws], WORKERS)
        for (_, calibration), D_pred in zip(draws, D_out):
            test = [i for i in range(len(study.runs)) if i not in calibration]
            for fc, m in CELLS:
                rows.append(dict(sensor_set=sensor_set, inputs=design.Z[0].shape[1], fc=fc, m=m,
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
