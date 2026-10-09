import numpy as np
from sklearn.linear_model import Ridge

from strain.map import fit, make_design, predict


def test_m0_is_sklearn_ridge_on_calibration_standardized_inputs():
    rng = np.random.default_rng(1)
    inputs = [rng.normal(size=(200, 6)) * [1, 5, 0.1, 2, 3, 1] + rng.normal(size=6) for _ in range(5)]
    targets = [x @ rng.normal(size=(6, 4)) + rng.normal(size=(200, 4)) for x in inputs]
    design = make_design(inputs, targets)
    calibration = [0, 2, 3]

    X, Y = np.vstack([inputs[i] for i in calibration]), np.vstack([targets[i] for i in calibration])
    mean, sd = X.mean(0), X.std(0) + 1e-9
    reference = Ridge(alpha=1e-3).fit((X - mean) / sd, Y).predict((inputs[4] - mean) / sd)
    assert np.allclose(predict(design, 4, fit(design, calibration)), reference, atol=1e-8)
