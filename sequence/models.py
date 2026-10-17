"""The sequence models: one of the networks of networks.py with one of the output paths below, and the inputs each
path reads.

Every model reads the raw channels x [n, 6] of a run, the four chamber pressures p = (PA1, PB1, PA2, PB2) in bar
followed by the two boom angles in degrees, and predicts the R_min strain of gauges 1, 2, 4, 5 standardised with the
training runs' mean and sd. No payload is read. The output paths:

- `Direct`: the network maps the six standardised channels to the strain. The Transformer without LayerNorm is used
  only this way, to test whether LayerNorm is what stops the Transformer's output from growing with the pressures.
- `StaticsHead`: y_j = sum_i (p_i / s_i) G_ij(c) + H_j(c), with s_i the training sd of pressure i. The network reads
  only a scale-free context c (boom angles and pressure direction p/|p|) and outputs the coefficients G (`gains` in
  the code) and the pose term H.
  At fixed pose and pressure direction the output is therefore affine in the pressure magnitude, the form of M0 and
  of a static boom. The bounded head limits each coefficient to G = a + b tanh(o), with a, b learned per pressure and
  gauge.
- `MagnitudeHead`, the magnitude-input control: the head, with |p_i| added to the gains' context, so the output is no
  longer affine in the pressure magnitude.
- `RevIN`, the RevIN control: `Homogeneous`'s inputs rescaled per window. With r the RMS of p_i / s_i over the window's
  samples and chambers, the network reads p / (s r), standardised, and the angles, and strain = strain_sd * r * f.
  Exactly proportional to the pressures at fixed angles, with no additive pose term.
- `Homogeneous`: the network reads the pressures divided by their training sd, not centred, and the standardised
  angles; with the homogeneous TCN (networks.py) its output is of degree one in the pressures at fixed angles plus a
  pose term, by construction of the network rather than by an output head.
- `Chronos2Direct` and `Chronos2Head`: the pressures enter through the frozen Chronos-2 encoder
  (sequence/chronos_embeddings.py), as the leading principal components of its embedding; the direct model reads them
  with the standardised angles, never the pressures, so its output is of degree zero in the pressures; the head adds
  them to the gains' context.

The backbone comparison runs the Mamba-2 network, its LTI version and the ReLU TCN as `Direct` and with the bounded
`StaticsHead`, the homogeneous TCN as `Homogeneous`, and the ReLU TCN on the Chronos-2 embedding as `Chronos2Direct`
and with the bounded `Chronos2Head`.

The training statistics are buffers set by `standardise_on`, so a stored state dict holds the whole model.
"""
import hashlib
import os
from functools import partial
from pathlib import Path

import numpy as np
import torch
from torch import nn

from data.runs import INCLINOMETERS, PRESSURES
from sequence.networks import NETWORKS, WINDOW, windowed


def channels(run):
    """Raw channels [n, 6] of a run: the four chamber pressures, then the two boom angles.

    The channels are rounded to float32, the networks' precision, before any statistic is taken in float64; the
    reported models were trained and evaluated on channels rounded this way.
    """
    return np.c_[[run.signals[c] for c in PRESSURES + INCLINOMETERS]].T.astype(np.float32).astype(float)


def pressure_key(pressures):
    """SHA-256 of a run's pressures [n, 4] in float32: the name of its stored Chronos-2 embeddings."""
    return hashlib.sha256(pressures.astype(np.float32).tobytes()).hexdigest()


def channel_fingerprint(run_channels):
    """SHA-256 of the channels of every run, stored with each trained model. Models trained under different angle
    rules differ only in it, so each stage that scores stored models compares it with the channels it scores on."""
    return hashlib.sha256(np.concatenate(run_channels).tobytes()).hexdigest()


class SequenceModel(nn.Module):
    """The network and the strain standardisation shared by the output paths."""

    def __init__(self, network, input_channels, outputs, width=64):
        super().__init__()
        self.network = NETWORKS[network](input_channels, outputs, width=width)  # another width only in sensitivity
        self.window = WINDOW[network]
        self.register_buffer("strain_mean", torch.zeros(4, dtype=torch.float64))
        self.register_buffer("strain_sd", torch.ones(4, dtype=torch.float64))

    def standardise_on(self, channels, strain):
        """Take the training statistics from the training runs' raw channels and R_min strain."""
        y = np.vstack(strain)
        self.strain_mean.copy_(torch.from_numpy(y.mean(0)))
        self.strain_sd.copy_(torch.from_numpy(y.std(0)))

    def standardised_strain(self, strain):
        return (strain - self.strain_mean.numpy()) / self.strain_sd.numpy()

    def strain(self, x):
        """Predicted strain [n, 4] of a run from its raw channels, by a model on the CPU."""
        return self.strain_from_inputs(torch.tensor(self.inputs(x), dtype=torch.float32))

    def strain_from_inputs(self, inputs):
        """Predicted strain [n, 4] of a run from its network inputs, a float32 tensor on the model's device."""
        return windowed(self, inputs, self.window) * self.strain_sd.cpu().numpy() + self.strain_mean.cpu().numpy()

    def forward(self, inputs):
        return self.network(inputs)


class Direct(SequenceModel):
    def __init__(self, network, width=64):
        super().__init__(network, 6, 4, width)
        self.register_buffer("channel_mean", torch.zeros(6, dtype=torch.float64))
        self.register_buffer("channel_sd", torch.ones(6, dtype=torch.float64))

    def standardise_on(self, channels, strain):
        super().standardise_on(channels, strain)
        x = np.vstack(channels)
        self.channel_mean.copy_(torch.from_numpy(x.mean(0)))
        self.channel_sd.copy_(torch.from_numpy(x.std(0)))

    def inputs(self, x):
        return (x - self.channel_mean.numpy()) / self.channel_sd.numpy()


class StaticsHead(SequenceModel):
    context_channels = 6

    def __init__(self, network, bounded):
        super().__init__(network, self.context_channels, 16 + 4)
        self.bounded = bounded
        if bounded:
            self.gain_centre = nn.Parameter(torch.zeros(4, 4))
            self.gain_scale = nn.Parameter(torch.ones(4, 4))
        self.register_buffer("context_mean", torch.zeros(self.context_channels, dtype=torch.float64))
        self.register_buffer("context_sd", torch.ones(self.context_channels, dtype=torch.float64))
        self.register_buffer("pressure_sd", torch.ones(4, dtype=torch.float64))

    @staticmethod
    def context(x):
        """Boom angles and pressure direction p/|p|: unchanged when the pressures are scaled."""
        return np.c_[x[:, 4:], x[:, :4] / np.linalg.norm(x[:, :4], axis=1, keepdims=True)]

    def standardise_on(self, channels, strain):
        super().standardise_on(channels, strain)
        c = np.vstack([self.context(x) for x in channels])
        self.context_mean.copy_(torch.from_numpy(c.mean(0)))
        self.context_sd.copy_(torch.from_numpy(c.std(0)))
        self.pressure_sd.copy_(torch.from_numpy(np.vstack([x[:, :4] for x in channels]).std(0)))

    def inputs(self, x):
        """The standardised context, then the pressures divided by their training sd (not centred)."""
        context = (self.context(x) - self.context_mean.numpy()) / self.context_sd.numpy()
        return np.c_[context, x[:, :4] / self.pressure_sd.numpy()]

    def forward(self, inputs):
        out = self.network(inputs[..., :self.context_channels])
        gains = out[..., :16].reshape(*out.shape[:-1], 4, 4)  # [..., pressure, gauge]
        if self.bounded:
            gains = self.gain_centre + self.gain_scale * torch.tanh(gains)
        pressures = inputs[..., self.context_channels:]
        return (pressures[..., :, None] * gains).sum(-2) + out[..., 16:]


class MagnitudeHead(StaticsHead):
    context_channels = 10

    @staticmethod
    def context(x):
        """The head's context and the pressure magnitudes |p_i|."""
        return np.c_[StaticsHead.context(x), np.abs(x[:, :4])]


class Homogeneous(SequenceModel):
    def __init__(self, network):
        super().__init__(network, 6, 4)
        self.register_buffer("pressure_sd", torch.ones(4, dtype=torch.float64))
        self.register_buffer("angle_mean", torch.zeros(2, dtype=torch.float64))
        self.register_buffer("angle_sd", torch.ones(2, dtype=torch.float64))

    def standardise_on(self, channels, strain):
        super().standardise_on(channels, strain)
        x = np.vstack(channels)
        self.pressure_sd.copy_(torch.from_numpy(x[:, :4].std(0)))
        self.angle_mean.copy_(torch.from_numpy(x[:, 4:].mean(0)))
        self.angle_sd.copy_(torch.from_numpy(x[:, 4:].std(0)))

    def inputs(self, x):
        """The pressures divided by their training sd (not centred, so that scaling them scales the network's pressure
        input), then the standardised angles."""
        return np.c_[x[:, :4] / self.pressure_sd.numpy(), (x[:, 4:] - self.angle_mean.numpy()) / self.angle_sd.numpy()]


class RevIN(Homogeneous):
    def __init__(self, network):
        super().__init__(network)
        self.register_buffer("ratio_mean", torch.zeros(4))
        self.register_buffer("ratio_sd", torch.ones(4))
        # The model's target is the standardised strain (y - strain_mean) / strain_sd, so r f - offset with
        # offset = strain_mean / strain_sd makes the strain y = strain_sd * r * f.
        self.register_buffer("offset", torch.zeros(4))

    def standardise_on(self, channels, strain):
        """Besides the input statistics, the mean and sd of p / (s r) over non-overlapping windows of the training
        runs."""
        super().standardise_on(channels, strain)
        ratios = []
        for run in channels:
            scaled = self.inputs(run)[:, :4]
            for a in range(0, len(scaled) - self.window + 1, self.window):
                w = scaled[a:a + self.window]
                ratios.append(w / np.sqrt(np.mean(w ** 2)))
        ratios = np.vstack(ratios)
        self.ratio_mean.copy_(torch.tensor(ratios.mean(0), dtype=torch.float32))
        self.ratio_sd.copy_(torch.tensor(ratios.std(0), dtype=torch.float32))
        y = np.vstack(strain)
        self.offset.copy_(torch.tensor(y.mean(0) / y.std(0), dtype=torch.float32))

    def forward(self, inputs):
        p = inputs[..., :4]
        r = p.pow(2).mean((-2, -1), keepdim=True).sqrt()  # one scale per window
        z = torch.cat([(p / r - self.ratio_mean) / self.ratio_sd, inputs[..., 4:]], -1)
        return r * self.network(z) - self.offset


EMBEDDING_COMPONENTS = 32


def chronos2_embedding(x):
    """Chronos-2 embedding track [n, 768] of a run's raw channels x [n, 6]: each sample's 16-sample patch embedding,
    averaged over the 512-sample windows that cover it. Read from the output of sequence/chronos_embeddings.py, found by
    pressure_key (a run scaled by s has its own entry)."""
    stored = np.load(Path(os.environ["SEQUENCE_MODELS_DIR"]) / "chronos2_embeddings" / f"{pressure_key(x[:, :4])}.npz")
    total, count = np.zeros((len(x), stored["patches"].shape[-1])), np.zeros((len(x), 1))
    for a, patches in zip(stored["starts"], stored["patches"]):
        total[a:a + 16 * len(patches)] += np.repeat(patches, 16, 0)
        count[a:a + 16 * len(patches)] += 1
    return total / count


def embedding_components(channels):
    """(mean, basis [768, EMBEDDING_COMPONENTS]) of the leading principal components of the runs' embedding tracks,
    whitened: (track - mean) @ basis has unit variance per component over the samples of the runs."""
    first, second, samples = 0, 0, 0
    for x in channels:
        track = chronos2_embedding(x)
        first, second, samples = first + track.sum(0), second + track.T @ track, samples + len(track)
    mean = first / samples
    variance, vectors = np.linalg.eigh(second / samples - np.outer(mean, mean))  # ascending
    leading = slice(-1, -EMBEDDING_COMPONENTS - 1, -1)
    return mean, vectors[:, leading] / np.sqrt(variance[leading])


class Chronos2Direct(SequenceModel):
    def __init__(self, network):
        super().__init__(network, EMBEDDING_COMPONENTS + 2, 4)
        self.register_buffer("embedding_mean", torch.zeros(768, dtype=torch.float64))
        self.register_buffer("embedding_basis", torch.zeros(768, EMBEDDING_COMPONENTS, dtype=torch.float64))
        self.register_buffer("angle_mean", torch.zeros(2, dtype=torch.float64))
        self.register_buffer("angle_sd", torch.ones(2, dtype=torch.float64))

    def standardise_on(self, channels, strain):
        super().standardise_on(channels, strain)
        mean, basis = embedding_components(channels)
        self.embedding_mean.copy_(torch.from_numpy(mean))
        self.embedding_basis.copy_(torch.from_numpy(basis))
        x = np.vstack(channels)
        self.angle_mean.copy_(torch.from_numpy(x[:, 4:].mean(0)))
        self.angle_sd.copy_(torch.from_numpy(x[:, 4:].std(0)))

    def inputs(self, x):
        """The embedding's principal components, then the standardised angles; no pressure enters otherwise."""
        components = (chronos2_embedding(x) - self.embedding_mean.numpy()) @ self.embedding_basis.numpy()
        return np.c_[components, (x[:, 4:] - self.angle_mean.numpy()) / self.angle_sd.numpy()]


class Chronos2Head(StaticsHead):
    context_channels = 6 + EMBEDDING_COMPONENTS

    def __init__(self, network, bounded):
        super().__init__(network, bounded)
        self.register_buffer("embedding_mean", torch.zeros(768, dtype=torch.float64))
        self.register_buffer("embedding_basis", torch.zeros(768, EMBEDDING_COMPONENTS, dtype=torch.float64))

    def context(self, x):
        """The head's context and the embedding's principal components, all unchanged when the pressures are scaled."""
        components = (chronos2_embedding(x) - self.embedding_mean.numpy()) @ self.embedding_basis.numpy()
        return np.c_[StaticsHead.context(x), components]

    def standardise_on(self, channels, strain):
        mean, basis = embedding_components(channels)
        self.embedding_mean.copy_(torch.from_numpy(mean))
        self.embedding_basis.copy_(torch.from_numpy(basis))
        super().standardise_on(channels, strain)


MODELS = {
    "transformer": partial(Direct, "transformer"),
    "lstm": partial(Direct, "lstm"),
    "transformer_no_layernorm": partial(Direct, "transformer_no_layernorm"),
    "transformer_head": partial(StaticsHead, "transformer", bounded=False),
    "transformer_bounded_head": partial(StaticsHead, "transformer", bounded=True),
    "lstm_head": partial(StaticsHead, "lstm", bounded=False),
    "transformer_bounded_magnitude_head": partial(MagnitudeHead, "transformer", bounded=True),
    "lstm_magnitude_head": partial(MagnitudeHead, "lstm", bounded=False),
    "transformer_revin": partial(RevIN, "transformer"),
    "lstm_revin": partial(RevIN, "lstm"),
    "mamba2": partial(Direct, "mamba2"),
    "mamba2_bounded_head": partial(StaticsHead, "mamba2", bounded=True),
    "lti_ssm": partial(Direct, "lti_ssm"),
    "lti_ssm_bounded_head": partial(StaticsHead, "lti_ssm", bounded=True),
    "relu_tcn": partial(Direct, "relu_tcn"),
    "relu_tcn_bounded_head": partial(StaticsHead, "relu_tcn", bounded=True),
    "homogeneous_tcn": partial(Homogeneous, "homogeneous_tcn"),
    "chronos2": partial(Chronos2Direct, "relu_tcn"),
    "chronos2_bounded_head": partial(Chronos2Head, "relu_tcn", bounded=True),
}
