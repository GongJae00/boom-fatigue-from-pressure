import numpy as np
import pytest
import torch

from damage.miner import measured_damage
from data.study import WORKERS, load_study
from sequence.models import MODELS
from sequence.scaling import scaled
from sequence.seed_check import CONSTRUCTORS
from strain.inputs import map_inputs
from strain.map import make_design


@pytest.fixture(scope="session")
def study():
    return load_study(WORKERS)


@pytest.fixture(scope="session")
def design(study):
    """Design of the reported map: pressures x pose inputs against the R_min strain."""
    return make_design(map_inputs(study.runs, "pressures_pose"), study.strain)


@pytest.fixture(scope="session")
def measured(study):
    return measured_damage(study.strain, WORKERS)


def synthetic_run(n=2048):
    """Raw channels [n, 6] (pressures in bar, then angles in degrees) and strain [n, 4] of an invented run."""
    rng = np.random.default_rng(3)
    t = np.arange(n) / 57.7
    pressures = np.c_[[60 + 40 * np.sin(0.7 * t + k) + rng.normal(0, 5, n) for k in range(4)]].T
    angles = np.c_[20 + 10 * np.sin(0.2 * t), 70 + 15 * np.cos(0.3 * t)]
    return np.c_[pressures, angles], rng.normal(0, 50, (n, 4))


def untrained(model_name, seed=0):
    """The model with its initial weights drawn after torch.manual_seed(seed), standardised on the invented run, in
    evaluation mode; and the run's raw channels."""
    torch.manual_seed(seed)
    model = {**MODELS, **CONSTRUCTORS}[model_name]()
    x, y = synthetic_run()
    model.standardise_on([x], [y])
    return model.eval(), x


def deviation_from_affine(model_name):
    """max |(y(1.6p) - y(p)) - 2 (y(1.3p) - y(p))| relative to the output's size, angles fixed: 0 for an output affine
    in the pressure magnitude."""
    model, x = untrained(model_name)
    y = {s: model.strain(scaled(x, s)) for s in (1.0, 1.3, 1.6)}
    size = np.abs(y[1.0] - model.strain_mean.numpy()).max()
    return np.abs((y[1.6] - y[1.0]) - 2 * (y[1.3] - y[1.0])).max() / size
