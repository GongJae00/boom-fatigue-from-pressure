"""The sequence networks: a two-layer bidirectional LSTM, a ReLU dilated convolution network (TCN), a patch
Transformer encoder, and a bidirectional Mamba-2 network, run without selection as the LTI state-space model (LTI SSM)
and with selection as Mamba-2.

Each maps a batch of windows [batch, window, channels] to [batch, window, outputs]. A whole run is predicted from
overlapping windows (`windowed`).
"""
from functools import partial

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

# Samples per window, in training and in prediction.
WINDOW = {"transformer": 512, "lstm": 256, "mamba2": 256, "lti_ssm": 256, "relu_tcn": 256}
PATCH = 16  # samples per Transformer token
DILATIONS = (1, 2, 4, 8, 16, 1, 2, 4, 8, 16)  # TCN layers, kernel 3: receptive field 125 samples (2.2 s)
CHUNK = 64  # samples per chunk of the state-space scan
HEADDIM, STATE, KERNEL = 16, 16, 4  # Mamba-2 mixer: channels per head, state size, causal convolution width


class PatchTransformer(nn.Module):
    """PatchTST-style encoder: each token embeds 16 consecutive samples of every channel; learned position
    embeddings, three pre-norm encoder layers (width 64, 4 attention heads, feed-forward twice the width, dropout 0.1),
    and a linear readout of each token back to its 16 samples. Another width is used only by sequence.sensitivity."""

    def __init__(self, channels, outputs, width=64):
        super().__init__()
        self.embed = nn.Linear(channels * PATCH, width)
        self.position = nn.Parameter(torch.zeros(WINDOW["transformer"] // PATCH, width))
        layer = nn.TransformerEncoderLayer(width, 4, 2 * width, dropout=0.1, batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(layer, 3, enable_nested_tensor=False)  # three copies of `layer`
        self.readout = nn.Linear(width, outputs * PATCH)
        self.outputs = outputs

    def tokens(self, x):
        return self.embed(x.reshape(len(x), WINDOW["transformer"] // PATCH, -1)) + self.position

    def forward(self, x):
        return self.readout(self.encoder(self.tokens(x))).reshape(len(x), WINDOW["transformer"], self.outputs)

    def linear_path_and_branches(self, x):
        """The output split exactly into the linear path readout(tokens), affine in x, and the contribution of the
        attention and feed-forward branches, readout(encoder(tokens)) - readout(tokens); concatenated on the last axis.
        The readout's bias stays in the linear path."""
        tokens = self.tokens(x)
        linear = self.readout(tokens)
        branches = self.readout(self.encoder(tokens)) - linear
        shape = len(x), WINDOW["transformer"], self.outputs
        return torch.cat([linear.reshape(shape), branches.reshape(shape)], -1)


class BiLSTM(nn.Module):
    """Two bidirectional LSTM layers of 64 units per direction (another width only in sequence.sensitivity) and a linear
    readout of each time step."""

    def __init__(self, channels, outputs, width=64):
        super().__init__()
        self.lstm = nn.LSTM(channels, width, 2, batch_first=True, bidirectional=True)
        self.readout = nn.Linear(2 * width, outputs)

    def forward(self, x):
        return self.readout(self.lstm(x)[0])


def segment_sums(log_decay):
    """S[..., t, s] = sum of log_decay[..., r] over s < r <= t, and -inf where t < s: the log of the decay of a state
    written at time s by the time it is read at t. Summed by a masked cumulative sum rather than as a difference of two
    cumulative sums, which loses precision."""
    steps = log_decay.shape[-1]
    repeated = log_decay[..., :, None].expand(*log_decay.shape, steps)  # [..., r, s]
    lower = torch.ones(steps, steps, dtype=torch.bool, device=log_decay.device).tril()
    sums = repeated.masked_fill(~lower.tril(-1), 0).cumsum(-2)
    return sums.masked_fill(~lower, -torch.inf)


def state_space_scan(x, dt, A, B, C):
    """Output y [batch, time, head, headdim] of the recurrence, per head h,

        state_t = exp(dt_t A_h) state_{t-1} + dt_t x_t B_t^T,    y_t = state_t C_t     (state [headdim, state size]),

    computed in Mamba-2's chunked (SSD) form. Time is cut into chunks of CHUNK samples. Within a chunk the output is the
    quadratic form y_t = sum_{s <= t} exp(A_h sum_{s<r<=t} dt_r) (C_t . B_s) dt_s x_s, a causal decay mask times C B^T.
    The state entering a chunk carries everything before it: it adds exp(A_h sum_{start<=r<=t} dt_r) state C_t, and the
    recurrence passes it from chunk to chunk, decayed over the chunk and plus the chunk's own inputs. The decay tensors
    are [chunk, CHUNK, CHUNK] instead of [time, time]. x [batch, time, head, headdim]; dt [batch, time, head] > 0;
    A [head] < 0; B, C [batch, time, state size], shared by the heads.

    The window is zero-padded at its end to whole chunks (x = 0, dt = 0); the scan is causal, so the padding does not
    reach the outputs kept."""
    batch, steps, heads, headdim = x.shape
    pad = -steps % CHUNK
    x, dt, B, C = (F.pad(v, (0, 0) * (v.dim() - 2) + (0, pad)) for v in (x, dt, B, C))
    chunks = x.shape[1] // CHUNK

    log_decay = (dt * A).reshape(batch, chunks, CHUNK, heads).permute(0, 3, 1, 2)  # [batch, head, chunk, t]
    inputs = (x * dt[..., None]).reshape(batch, chunks, CHUNK, heads, headdim).permute(0, 3, 1, 2, 4)  # dt_s x_s
    B, C = B.reshape(batch, 1, chunks, CHUNK, -1), C.reshape(batch, 1, chunks, CHUNK, -1)  # one copy for every head

    decay = torch.exp(segment_sums(log_decay))  # [batch, head, chunk, t, s]
    within_chunk = (decay * (C @ B.transpose(-1, -2))) @ inputs  # [batch, head, chunk, t, headdim]

    # State at each chunk's end from the chunk's own inputs ([batch, head, chunk, headdim, state]), then the recurrence
    # over chunks for the state entering each chunk.
    chunk_states = (decay[..., -1, :, None] * inputs).transpose(-1, -2) @ B
    chunk_decay = torch.exp(log_decay.sum(-1))
    state, entering = torch.zeros_like(chunk_states[:, :, 0]), []
    for k in range(chunks):
        entering.append(state)
        state = chunk_decay[:, :, k, None, None] * state + chunk_states[:, :, k]
    from_entering = torch.exp(log_decay.cumsum(-1))[..., None] * (C @ torch.stack(entering, 2).transpose(-1, -2))

    y = (within_chunk + from_entering).permute(0, 2, 3, 1, 4).reshape(batch, chunks * CHUNK, heads, headdim)
    return y[:, :steps]


class Mamba2Mixer(nn.Module):
    """One direction of the Mamba-2 mixer (Dao & Gu 2024; mamba_ssm/modules/mamba2.py with one group).

    The input u [batch, time, width] is projected to a gate z and the scanned signal x (2 x width channels, in heads of
    HEADDIM) and, when selective, to B, C (state size STATE) and the step dt of every head: these make the scan's input
    weights, read-out and decay depend on the input. A causal depthwise convolution (KERNEL samples) and SiLU act on x,
    B and C. The scan's output plus D x is multiplied by SiLU(z), RMS-normalised and projected back to width channels,
    so the mixer's output does not grow with the amplitude of u.

    With selective=False the mixer is the same with B, C and dt learned constants: the scan is linear and time-invariant
    in x, and since B and C then enter only through C . B, each head filters x with one exponential of time constant
    1 / (dt |A_h|). Initialisation as mamba_ssm: dt log-uniform in [0.001, 0.1], A_h uniform in [1, 16], D = 1.
    """

    def __init__(self, width=64, selective=True):
        super().__init__()
        inner = 2 * width
        heads = inner // HEADDIM
        convolved = inner + (2 * STATE if selective else 0)  # x, then B and C when selective
        self.selective, self.inner, self.heads, self.convolved = selective, inner, heads, convolved
        self.in_proj = nn.Linear(width, inner + convolved + (heads if selective else 0), bias=False)
        self.conv = nn.Conv1d(convolved, convolved, KERNEL, groups=convolved, padding=KERNEL - 1)
        if not selective:
            self.B = nn.Parameter(torch.randn(STATE) / STATE ** 0.25)
            self.C = nn.Parameter(torch.randn(STATE) / STATE ** 0.25)
        dt = torch.exp(torch.rand(heads) * (np.log(0.1) - np.log(0.001)) + np.log(0.001))
        self.dt_bias = nn.Parameter(dt + torch.log(-torch.expm1(-dt)))  # softplus(dt_bias) = dt
        self.A_log = nn.Parameter(torch.log(torch.empty(heads).uniform_(1, 16)))
        self.D = nn.Parameter(torch.ones(heads))
        self.norm = nn.RMSNorm(inner, eps=1e-5)
        self.out_proj = nn.Linear(inner, width, bias=False)

    def forward(self, u):
        batch, steps, _ = u.shape
        projected = self.in_proj(u)
        z, xBC = projected[..., :self.inner], projected[..., self.inner:self.inner + self.convolved]
        xBC = F.silu(self.conv(xBC.transpose(1, 2))[..., :steps].transpose(1, 2))  # first `steps` outputs: causal

        x = xBC[..., :self.inner].reshape(batch, steps, self.heads, -1)
        if self.selective:
            B, C = xBC[..., self.inner:self.inner + STATE], xBC[..., self.inner + STATE:]
            dt = F.softplus(projected[..., -self.heads:] + self.dt_bias)
        else:
            B, C = self.B.expand(batch, steps, -1), self.C.expand(batch, steps, -1)
            dt = F.softplus(self.dt_bias).expand(batch, steps, -1)

        y = state_space_scan(x, dt, -torch.exp(self.A_log), B, C) + self.D[:, None] * x
        return self.out_proj(self.norm(y.reshape(batch, steps, self.inner) * F.silu(z)))


class BidirectionalMamba2Layer(nn.Module):
    """Pre-norm residual layer u + forward(RMSNorm(u)) + backward(RMSNorm(u)), where `backward` is a second mixer with
    its own parameters run on the time-reversed window, so that the strain at t reads the window's past and future
    pressures, as the Transformer's and the LSTM's do."""

    def __init__(self, width, selective):
        super().__init__()
        self.norm = nn.RMSNorm(width, eps=1e-5)
        self.forward_mixer = Mamba2Mixer(width, selective)
        self.backward_mixer = Mamba2Mixer(width, selective)

    def forward(self, u):
        v = self.norm(u)
        return u + self.forward_mixer(v) + self.backward_mixer(v.flip(1)).flip(1)


class Mamba2(nn.Module):
    """Linear embedding of each sample (width 64, the mixers' inner width twice that; another width only in
    sequence.sensitivity), two bidirectional Mamba-2 layers and a linear readout of each sample. As in the patch
    Transformer there is no norm before the readout, so readout(embedding) is a path affine in the inputs and only the
    mixers' outputs are normalised; selective=False gives the LTI state-space network."""

    def __init__(self, channels, outputs, selective=True, width=64):
        super().__init__()
        self.embed = nn.Linear(channels, width)
        self.layers = nn.Sequential(*[BidirectionalMamba2Layer(width, selective) for _ in range(2)])
        self.readout = nn.Linear(width, outputs)

    def forward(self, x):
        return self.readout(self.layers(self.embed(x)))


class DilatedTCN(nn.Module):
    """Non-causal dilated convolutions over time: a 1x1 input convolution to `width` channels, residual layers
    u + conv_d(ReLU(u)) (kernel 3, the dilations d of DILATIONS, zero padding at the window's edges) and a 1x1 readout.
    No attention and no normalisation: piecewise linear in the inputs, with biases."""

    def __init__(self, channels, outputs, width=64):
        super().__init__()
        self.embed = nn.Conv1d(channels, width, 1)
        self.layers = nn.ModuleList(nn.Conv1d(width, width, 3, dilation=d, padding=d) for d in DILATIONS)
        self.readout = nn.Conv1d(width, outputs, 1)

    def forward(self, x):
        u = self.embed(x.transpose(1, 2))  # [batch, channel, time]
        for conv in self.layers:
            u = u + conv(F.relu(u))
        return self.readout(u).transpose(1, 2)


NETWORKS = {"transformer": PatchTransformer, "lstm": BiLSTM, "mamba2": Mamba2,
            "lti_ssm": partial(Mamba2, selective=False), "relu_tcn": DilatedTCN}


def windowed(predict, x, window):
    """Prediction [n, outputs] of a run from windows that overlap by half, averaged (in float64) where they overlap.

    x is the run's network input, a float32 tensor [n, channels] on the device `predict` runs on; `predict` maps a
    batch of windows to [batch, window, outputs]; windows are evaluated 256 at a time. The run must be at least one
    window long (the shortest run has 1821 samples).
    """
    n = len(x)
    starts = list(range(0, n - window + 1, window // 2))
    if starts[-1] != n - window:
        starts.append(n - window)
    # Sample indices [window, position within the window].
    samples = torch.tensor(starts, device=x.device)[:, None] + torch.arange(window, device=x.device)

    with torch.no_grad():
        outputs = torch.cat([predict(x[samples[b:b + 256]]) for b in range(0, len(starts), 256)]).cpu().numpy()

    total, count = np.zeros((n, outputs.shape[-1])), np.zeros((n, 1))
    for a, output in zip(starts, outputs):
        total[a:a + window] += output
        count[a:a + window] += 1
    return total / count
