"""Light-to-heavy extrapolation: the map calibrated on the lightest payload alone, scored on the heavier payloads.

The statics model is calibrated on each of the 30 light-payload draws (data.draws.light_payload_draws: 10 of the 29
runs of 95 kg). Each map predicts the runs of 278 and 180 kg; the damage ratio Sum D_pred / Sum D_meas pools the four
gauges and the runs of one payload.

Verdict on the 278 kg runs: an (fc, m) cell passes when the 30 draw ratios converge
(damage.ratio.converged: median within +-10 %, at least 90 % of draws within +-20 %). The map extrapolates when all
four cells pass, partially when some do, and fails when none does.

Covariate shift: the lift-cylinder net force PA1 A_piston - PB1 A_rod of each scored payload against all samples of
the 95 kg runs, as the ratio of medians and the shares of samples above the 95 kg
99.5th percentile and maximum.
Run as `python -m calibration.light_to_heavy`; writes results/calibration/light_to_heavy.csv (per calibration and
scored payload) and results/calibration/light_to_heavy_coverage.csv.
"""
from pathlib import Path

import numpy as np
import pandas as pd

from damage.miner import CELLS, measured_damage
from damage.ratio import calibrated_damage, converged, ratio
from data.draws import light_payload_draws
from data.study import WORKERS, load_study
from strain.inputs import map_inputs
from strain.map import make_design
from strain.physics import lift_force

RESULTS = Path(__file__).resolve().parents[1] / "results" / "calibration"
LIGHT_PAYLOAD = 95
SCORED_PAYLOADS = (278, 180)
VERDICT_PAYLOAD = 278


def light_to_heavy_ratios(study, design, D_meas):
    """Damage ratio of every light-payload draw on every scored payload, as rows."""
    payload = study.payload
    draws = light_payload_draws(payload)
    D_out = calibrated_damage(design, draws, WORKERS)
    return [dict(draw=d, calibration_runs=len(runs), payload=P, fc=fc, m=m,
                 ratio=ratio(D_pred, D_meas, payload == P, slice(None), fc, m))
            for d, (runs, D_pred) in enumerate(zip(draws, D_out)) for P in SCORED_PAYLOADS for fc, m in CELLS]


def verdict(T):
    """('extrapolates' | 'partial' | 'fails', passing cells) of the light draws on the verdict payload."""
    draws = T[T.payload == VERDICT_PAYLOAD]
    passing = [(fc, m) for fc, m in CELLS if converged(draws[(draws.fc == fc) & (draws.m == m)].ratio)]
    if len(passing) == len(CELLS):
        return "extrapolates", passing
    return ("partial" if passing else "fails"), passing


def lift_force_coverage(study):
    """Lift-cylinder net force of each scored payload against the samples of the light payload, as rows."""
    def payload_force(P):
        return np.concatenate([lift_force(r.signals) for r in study.runs if r.payload == P])

    light = payload_force(LIGHT_PAYLOAD)
    rows = []
    for P in SCORED_PAYLOADS:
        heavy = payload_force(P)
        rows.append(dict(payload=P, light_payload=LIGHT_PAYLOAD, median_force_kN=np.median(heavy) / 1e3,
                         light_median_force_kN=np.median(light) / 1e3,
                         median_force_ratio=np.median(heavy) / np.median(light),
                         share_above_light_q995=np.mean(heavy > np.quantile(light, 0.995)),
                         share_above_light_max=np.mean(heavy > light.max())))
    return pd.DataFrame(rows)


def main():
    study = load_study(WORKERS)
    D_meas = measured_damage(study.strain, WORKERS)
    design = make_design(map_inputs(study.runs, "pressures_pose"), study.strain)
    T = pd.DataFrame(light_to_heavy_ratios(study, design, D_meas))
    T.to_csv(RESULTS / "light_to_heavy.csv", index=False)

    C = lift_force_coverage(study)
    C.to_csv(RESULTS / "light_to_heavy_coverage.csv", index=False)
    print(C.round(4).to_string(index=False))

    summary = T.groupby(["payload", "fc", "m"], sort=False).ratio.agg(
        median="median", low="min", high="max", within_20pct=lambda v: v.between(.8, 1.2).mean())
    print(summary.round(3).to_string())
    print(*verdict(T))


if __name__ == "__main__":
    main()
