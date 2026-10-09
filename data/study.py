"""The 108 runs with their R_min reference strain, shared by every reported table.

Calibration draws refer to runs by their index in this list.
"""
import os
from dataclasses import dataclass
from multiprocessing import get_context

import numpy as np

from data.reference import reference_strain
from data.runs import Run, read_run, run_paths

WORKERS = len(os.sched_getaffinity(0))  # process-pool size: the CPUs this process may run on, as set by taskset


@dataclass
class Study:
    runs: list[Run]
    strain: list  # R_min reference strain per run, [n_i, 4] for gauges 1, 2, 4, 5

    @property
    def payload(self):
        return np.array([r.payload for r in self.runs])

    @property
    def mode(self):
        return np.array([r.mode for r in self.runs])

    @property
    def minutes(self):
        return np.array([r.minutes for r in self.runs])


def run_with_reference(path):
    run = read_run(path)
    return run, reference_strain(run.signals)


def load_study(workers):
    with get_context("fork").Pool(workers) as pool:
        loaded = pool.map(run_with_reference, run_paths())
    return Study(runs=[run for run, _ in loaded], strain=[strain for _, strain in loaded])
