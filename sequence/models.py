"""The sequence models: one of the networks of networks.py with one of the output paths below, and the inputs each
path reads.

Every model reads the raw channels x [n, 6] of a run, the four chamber pressures p = (PA1, PB1, PA2, PB2) in bar
followed by the two boom angles in degrees, and predicts the reference strain of gauges 1, 2, 4, 5 standardised with
the training runs' mean and sd. No payload is read. The output paths:

- `Direct`: the network maps the six standardised channels to the strain.
- `StaticsHead`: y_j = sum_i (p_i / s_i) G_ij(c) + H_j(c), with s_i the training sd of pressure i. The network reads
  only a context c that scaling the pressures leaves unchanged, the boom angles and the pressure composition p/|p|,
  and outputs the coefficients G and the pose term H. At a fixed pose and pressure composition the output is therefore
  affine in the pressure magnitude, the form of the statics model. The bounded head limits each coefficient to
  G = a + b tanh(o), with a and b (gain_centre, gain_scale) learned per pressure and gauge.
- `MagnitudeHead`, the magnitude-input control: the head with |p_i| added to the context, so the output is no longer
  affine in the pressure magnitude.

The training statistics are buffers set by `standardise_on`, so a stored state dict holds the whole model.
"""
import hashlib
from functools import partial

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
        """Take the training statistics from the training runs' raw channels and reference strain."""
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
        """Boom angles and pressure composition p/|p|: unchanged when the pressures are scaled."""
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

    def coefficients(self, context):
        """The coefficients G [..., pressure, gauge] and the pose term H [..., gauge] the network outputs from the
        standardised context."""
        out = self.network(context)
        G = out[..., :16].reshape(*out.shape[:-1], 4, 4)
        if self.bounded:
            G = self.gain_centre + self.gain_scale * torch.tanh(G)
        return G, out[..., 16:]

    def forward(self, inputs):
        G, H = self.coefficients(inputs[..., :self.context_channels])
        pressures = inputs[..., self.context_channels:]
        return (pressures[..., :, None] * G).sum(-2) + H


class MagnitudeHead(StaticsHead):
    context_channels = 10

    @staticmethod
    def context(x):
        """The head's context and the pressure magnitudes |p_i|."""
        return np.c_[StaticsHead.context(x), np.abs(x[:, :4])]


# Every model sequence.train trains, seeds 20-22 on the three folds.
MODELS = {
    "transformer": partial(Direct, "transformer"),
    "lstm": partial(Direct, "lstm"),
    "transformer_bounded_head": partial(StaticsHead, "transformer", bounded=True),
    "lstm_head": partial(StaticsHead, "lstm", bounded=False),
    "transformer_bounded_magnitude_head": partial(MagnitudeHead, "transformer", bounded=True),
    "lstm_magnitude_head": partial(MagnitudeHead, "lstm", bounded=False),
    "mamba2": partial(Direct, "mamba2"),
    "mamba2_bounded_head": partial(StaticsHead, "mamba2", bounded=True),
    "lti_ssm": partial(Direct, "lti_ssm"),
    "lti_ssm_bounded_head": partial(StaticsHead, "lti_ssm", bounded=True),
    "relu_tcn": partial(Direct, "relu_tcn"),
    "relu_tcn_bounded_head": partial(StaticsHead, "relu_tcn", bounded=True),
}
# The direct output and the statics head of each backbone, in the order of MODELS.
DIRECT = ["transformer", "lstm", "mamba2", "lti_ssm", "relu_tcn"]
HEADS = ["transformer_bounded_head", "lstm_head", "mamba2_bounded_head", "lti_ssm_bounded_head",
         "relu_tcn_bounded_head"]
# The models the tables report, in the order of MODELS: the direct outputs, the heads and the Transformer's
# magnitude-input control. The LSTM's control enters only the five-seed check (sequence/seed_check.py).
TABLE_MODELS = [name for name in MODELS if name != "lstm_magnitude_head"]
