"""The compared backbones' networks: the state-space scan against its recurrence, the causality of one Mamba-2
direction, the Chronos-2 embedding track, the degree of each model in the pressures at fixed angles, and the shapes,
sizes and seeding of the models. Untrained networks on an invented run, with invented Chronos-2 embeddings; nothing is
read from the study."""
import numpy as np
import pytest
import torch

from conftest import deviation_from_affine, synthetic_run, untrained
from sequence.models import chronos2_embedding, pressure_key
from sequence.networks import HomogeneousTCN, Mamba2Mixer, state_space_scan
from sequence.scaling import scaled


BACKBONE_MODELS = ["mamba2", "mamba2_bounded_head", "lti_ssm", "lti_ssm_bounded_head", "relu_tcn",
                   "relu_tcn_bounded_head", "homogeneous_tcn", "chronos2", "chronos2_bounded_head"]


@pytest.fixture(autouse=True)
def stored_embeddings(tmp_path, monkeypatch):
    """Invented Chronos-2 window embeddings of the invented run, stored as sequence/chronos_embeddings.py stores them,
    the same for every pressure scale used here (Chronos-2 standardises each window, so scaling leaves them unchanged).
    Returns the window starts and patch embeddings."""
    monkeypatch.setenv("SEQUENCE_MODELS_DIR", str(tmp_path))
    (tmp_path / "chronos2_embeddings").mkdir()
    x, _ = synthetic_run()
    starts = np.r_[0:len(x) - 512 + 1:256, len(x) - 520]  # the last window not on the 256 grid
    patches = np.random.default_rng(4).normal(size=(len(starts), 32, 768)).astype(np.float32)
    for s in (1.0, 1.3, 1.6, 1.7):
        np.savez(tmp_path / "chronos2_embeddings" / f"{pressure_key(scaled(x, s)[:, :4])}.npz", starts=starts,
                 patches=patches)
    return starts, patches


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


def test_homogeneous_tcn_has_degree_one_in_pressure():
    """f(lambda p, theta) - f(0, theta) = lambda (f(p, theta) - f(0, theta)) for lambda > 0, f(0, theta) = h(theta) the
    pose term. In float64, so the identity holds to rounding."""
    torch.manual_seed(0)
    network = HomogeneousTCN(6, 4).double()
    x = torch.randn(3, 256, 6, dtype=torch.float64)
    zero = x.clone()
    zero[..., :4] = 0
    with torch.no_grad():
        pose_term = network(zero)
        for scale in (0.5, 1.7, 3.0):
            scaled_input = x.clone()
            scaled_input[..., :4] *= scale
            assert torch.allclose(network(scaled_input) - pose_term, scale * (network(x) - pose_term), rtol=0, atol=1e-11)


def test_embedding_track_averages_the_covering_windows(stored_embeddings):
    """Each sample's track is the mean, over the windows that cover it, of the embedding of its 16-sample patch."""
    starts, patches = stored_embeddings
    x, _ = synthetic_run()
    track = chronos2_embedding(x)
    for t in (0, 255, 256, 700, 1530, len(x) - 1):
        covering = [patches[w, (t - a) // 16] for w, a in enumerate(starts) if a <= t < a + 512]
        assert np.allclose(track[t], np.mean(covering, 0), rtol=0, atol=1e-6)


def test_chronos2_direct_has_degree_zero_in_pressure():
    """With embeddings unchanged by scaling, the direct model's prediction does not move when the pressures do."""
    model, x = untrained("chronos2")
    assert np.array_equal(model.strain(scaled(x, 1.3)), model.strain(x))


@pytest.mark.parametrize("model_name", ["homogeneous_tcn", "mamba2_bounded_head", "lti_ssm_bounded_head",
                                        "relu_tcn_bounded_head", "chronos2_bounded_head"])
def test_degree_one_models_are_affine_in_pressure_magnitude(model_name):
    """The homogeneous TCN and the bounded head on the Mamba-2, LTI SSM, ReLU TCN and Chronos-2 backbones:
    y(1.6p) - y(p) = 2 (y(1.3p) - y(p)), through the whole model (input standardisation, windowing and the strain
    scale)."""
    assert deviation_from_affine(model_name) < 1e-5


@pytest.mark.parametrize("model_name", ["mamba2", "lti_ssm", "relu_tcn"])
def test_direct_models_are_not_affine_in_pressure_magnitude(model_name):
    assert deviation_from_affine(model_name) > 0.01


@pytest.mark.parametrize("model_name", BACKBONE_MODELS)
def test_shape_size_and_seeding(model_name):
    """A run's prediction has the strain's shape; 1.0-1.4 x 10^5 parameters (the LTI network's in-projection has no
    B, C and dt rows; the Chronos-2 models count their readout only); the seed fixes the initial weights and a second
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
