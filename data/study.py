"""The 108 runs with their reference strain, shared by every reported table.

Calibration draws and hold-out splits refer to runs by their index in this list.
"""
import os
from dataclasses import dataclass
from functools import partial
from multiprocessing import get_context

import numpy as np

from data.reference import reference_strain
from data.runs import INCLINOMETER_CUTOFF, RUN6, Run, read_run, run_paths

WORKERS = len(os.sched_getaffinity(0))  # process-pool size: the CPUs this process may run on, as set by taskset


@dataclass
class Study:
    runs: list[Run]
    strain: list  # reference strain per run, [n_i, 4] for gauges 1, 2, 4, 5

    @property
    def payload(self):
        return np.array([r.payload for r in self.runs])

    @property
    def mode(self):
        return np.array([r.mode for r in self.runs])

    @property
    def minutes(self):
        return np.array([r.minutes for r in self.runs])

    @property
    def run6(self):
        """Index of run 6."""
        return next(i for i, r in enumerate(self.runs) if r.name.startswith(RUN6))


def held_out(payload, held):
    """(the runs of the other payloads, the runs of `held`): payload `held` held out of calibration or training."""
    return np.flatnonzero(payload != held).tolist(), np.flatnonzero(payload == held).tolist()


def run_with_reference(path, cutoff):
    run = read_run(path, cutoff)
    return run, reference_strain(run.signals)


def load_study(workers, cutoff=INCLINOMETER_CUTOFF):
    """Every run with its boom angles low-passed at `cutoff` Hz (data.runs.boom_angle). The reference strain does not
    depend on the angles."""
    with get_context("fork").Pool(workers) as pool:
        loaded = pool.map(partial(run_with_reference, cutoff=cutoff), run_paths())
    return Study(runs=[run for run, _ in loaded], strain=[strain for _, strain in loaded])
