"""Sensitivity of the statics model's hold-out damage ratios to the inclinometer low-pass (data.runs.boom_angle): the
cut-off at 1, 1.5, 2, 3 and 5 Hz and no low-pass, against the 2 Hz of every reported result.

The 2 Hz cut-off was set while tracing the statics model's over-estimate on run 6, the largest lift-valve step, whose
boom oscillates at 1.6 Hz. Per cut-off, the model is calibrated and validated as in statics.validation, and the
four-gauge damage ratio is pooled over the runs of each run type, of each payload and of run 6 alone, per (fc, m).

Run as `python -m statics.cutoff`.
"""
from multiprocessing import get_context

import numpy as np
import pandas as pd

from damage.miner import CELLS, damage_table, measured_damage
from damage.ratio import ratio
from data.runs import cutoff_label
from data.study import WORKERS, load_study
from statics.model import statics_inputs, statics_model
from statics.validation import RESULTS, held_out_strain

ANGLE_CUTOFFS = (1.0, 1.5, 2.0, 3.0, 5.0, None)  # Hz; None: no low-pass


def cutoff_rows(cutoff):
    """The pooled hold-out ratios with the boom angles low-passed at `cutoff` Hz, as rows."""
    study = load_study(WORKERS, cutoff)
    model = statics_model([statics_inputs(r.signals) for r in study.runs], study.strain)
    measured = measured_damage(study.strain, WORKERS)
    with get_context("fork").Pool(WORKERS) as pool:
        D_pred = np.array(pool.map(damage_table, held_out_strain(model, study.payload)))

    run_sets = {"step": study.mode == "step", "trajectory": study.mode == "trajectory",
                **{f"{P} kg": study.payload == P for P in sorted(set(study.payload))}, "run 6": [study.run6]}
    return [dict(angle_cutoff=cutoff_label(cutoff), runs=name, fc=fc, m=m,
                 ratio=ratio(D_pred, measured, runs, slice(None), fc, m))
            for name, runs in run_sets.items() for fc, m in CELLS]


def main():
    T = pd.DataFrame([row for cutoff in ANGLE_CUTOFFS for row in cutoff_rows(cutoff)])
    T.to_csv(RESULTS / "cutoff.csv", index=False)
    print(T.pivot_table(index=["runs", "fc", "m"], columns="angle_cutoff", values="ratio", sort=False).round(3))


if __name__ == "__main__":
    main()
