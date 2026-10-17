"""The compared backbones' networks: the state-space scan against its recurrence, the causality of one Mamba-2
direction, the direct outputs' departure from an affine response to the pressure magnitude, and the shapes, sizes and
seeding of the models. Untrained networks on an invented run; nothing is read from the study."""
import numpy as np
import pytest
import torch

from conftest import deviation_from_affine, untrained
from sequence.networks import Mamba2Mixer, state_space_scan


BACKBONE_MODELS = ["mamba2", "mamba2_bounded_head", "lti_ssm", "lti_ssm_bounded_head", "relu_tcn",
                   "relu_tcn_bounded_head"]


@pytest.mark.parametrize("selective", [True, False])
def test_scan_is_the_recurrence(selective):
    """The chunked form equals state_t = exp(dt_t A) state_{t-1} + dt_t x_t B_t^T, y_t = state_t C_t, in float64; for
    the LTI case with B, C and dt constant in time. 150 steps span three chunks, the last one padded."""
    generator = torch.Generator().manual_seed(1)
    batch, steps, heads, headdim, state = 2, 150, 3, 5, 4

    def draw(*shape):
        return torch.randn(*shape, generator=generator, dtype=torch.float64)

    x = draw(batch, steps, heads, headdim)
    A = -3 * torch.rand(heads, generator=generator, dtype=torch.float64)
    if selective:
        dt = 0.5 * torch.rand(batch, steps, heads, generator=generator, dtype=torch.float64)
        B, C = draw(batch, steps, state), draw(batch, steps, state)
    else:
        dt = (0.5 * torch.rand(heads, generator=generator, dtype=torch.float64)).expand(batch, steps, heads)
        B, C = draw(state).expand(batch, steps, state), draw(state).expand(batch, steps, state)

    hidden = torch.zeros(batch, heads, headdim, state, dtype=torch.float64)
    recurrence = []
    for t in range(steps):
        decay = torch.exp(dt[:, t] * A)[..., None, None]
        hidden = decay * hidden + dt[:, t, :, None, None] * x[:, t, :, :, None] * B[:, t, None, None, :]
        recurrence.append(hidden @ C[:, t, None, :, None])
    assert torch.allclose(state_space_scan(x, dt, A, B, C), torch.stack(recurrence, 1)[..., 0], rtol=0, atol=1e-12)


def test_scan_gradients_are_finite():
    """The -inf above the decay mask's diagonal must not leak NaN into the gradients."""
    torch.manual_seed(0)
    mixer = Mamba2Mixer()
    mixer(torch.randn(2, 64, 64)).sum().backward()
    assert all(torch.isfinite(p.grad).all() for p in mixer.parameters())


@pytest.mark.parametrize("selective", [True, False])
def test_forward_mixer_is_causal(selective):
    """Changing the input after time t leaves one direction's output up to t unchanged."""
    torch.manual_seed(0)
    mixer = Mamba2Mixer(selective=selective)
    u = torch.randn(1, 64, 64)
    changed = u.clone()
    changed[:, 40:] += torch.randn(1, 24, 64)
    with torch.no_grad():
        assert torch.equal(mixer(u)[:, :40], mixer(changed)[:, :40])
        assert not torch.allclose(mixer(u)[:, 40:], mixer(changed)[:, 40:])


@pytest.mark.parametrize("model_name", ["mamba2", "lti_ssm", "relu_tcn"])
def test_direct_models_are_not_affine_in_pressure_magnitude(model_name):
    assert deviation_from_affine(model_name) > 0.01


@pytest.mark.parametrize("model_name", BACKBONE_MODELS)
def test_shape_size_and_seeding(model_name):
    """A run's prediction has the strain's shape; 1.0-1.4 x 10^5 parameters (the LTI network's in-projection has no
    B, C and dt rows); the seed fixes the initial weights and a second
    prediction repeats the first exactly."""
    model, x = untrained(model_name, seed=20)
    again, _ = untrained(model_name, seed=20)
    other, _ = untrained(model_name, seed=21)
    weights = [p.detach() for p in model.parameters()]

    prediction = model.strain(x)
    assert prediction.shape == (len(x), 4)
    assert 1.0e5 <= sum(w.numel() for w in weights) <= 1.4e5
    assert all(torch.equal(w, v) for w, v in zip(weights, again.parameters()))
    assert not all(torch.equal(w, v) for w, v in zip(weights, other.parameters()))
    assert np.array_equal(model.strain(x), prediction)
