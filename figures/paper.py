"""The paper's figures, written to paper/figs/<name>.pdf and .png at their print width (80 mm in a column, 160 mm
across both), and its tables, written to paper/tables/<name>.csv.

    uv run python -m figures.paper [overview validation head_effect table1 table2 table3]

overview     Fig. 1 (160 mm). (a) The crane, its inputs and its gauges; (b) the three strain estimates: the statics
             model, a sequence network's direct output, and its statics head, in which the pressures bypass the network
             and multiply the coefficients it outputs; (c) the damage test: rainflow counting and Miner's rule, one
             payload held out at a time, and the damage ratio.
validation   Fig. 2 (80 mm). (a) Held-out-payload damage ratio of the statics model, per payload and per run type;
             (b) the share of fresh groups of 30 calibrations meeting the calibration criterion against the number of
             gauged calibration runs. Each panel carries its name; guides mark the criterion's intervals and 20 runs.
head_effect  Fig. 3 (80 mm). Each backbone's direct output joined to its statics head, per seed: the 278 kg damage
             ratio against (a) the strain R² with 95 kg and with 180 kg held out and (b) the damage gain d5(1.3),
             with the allowance band, a d5 = 1 guide in (b), and each group named in the panel.
table1       Table 1. Per payload: step and trajectory runs, step-run supply pressure and same-pose lift force.
table2       Table 2. The direct outputs and the statics model: output form at a fixed pose, strain R², 278 kg damage
             ratios and the damage gain d5(1.3).
table3       Table 3. The statics heads, the magnitude-input control and the statics model: 278 kg strain R², the damage
             ratios with 95, 180 (and run 6) and 278 kg (and its 90-bar runs) held out, and d5(1.3).

Every number is read from results/: data/force_ratio.csv, statics/ratio*.csv, statics/run_damage.csv,
statics/fresh_draws_summary.csv, sequence/ratio.csv, sequence/scaling.csv and sequence/table_backbones.csv. The crane
is drawn from the geometry in data/crane.py. Damage ratios of the sequence models are four-gauge ratios at fc 5 Hz and
m = 5, as min-max over the three training seeds.

One visual system: ink for the statics model, gray for the direct output of a sequence model, blue for the statics
head; the marker shape is the backbone in Fig. 3, and in Fig. 2 the shape is the low-pass cutoff (square 2 Hz, circle
5 Hz) and the fill the S-N exponent (open m = 3, filled m = 5). Times New Roman, labels 8 pt, ticks 7.5 pt. Tables give
two header rows where "<" and "^" join cells (write_table); in the body too, "<" joins a cell to the one on its left
and "^" to the one above, as for the output form the Transformer, LTI SSM and Mamba-2 share in Table 2.
"""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
from matplotlib.transforms import offset_copy

from damage.miner import CELLS
from data import crane
from sequence.scaling import SCALE
from sequence.score import ALLOWANCE_BAND

plt.switch_backend("Agg")  # files only, no window
ROOT = Path(__file__).resolve().parents[1]
RESULTS, FIGS, TABLES = ROOT / "results", ROOT / "paper" / "figs", ROOT / "paper" / "tables"
MM = 1 / 25.4
COLUMN = 80 * MM
INK, MUTED, GRID, BAND = "#1b1b1b", "#5a5955", "#dcdad5", "#eeede9"
TEXT, TICK = 9, 8.5  # pt, the labels and tick labels of every figure; reviewer 1 found 7-7.5 pt too small
STATICS, DIRECT, HEAD, LIGHT = INK, MUTED, "#3b6ea8", "#c9c7c1"
plt.rcParams.update({
    "font.family": "serif", "font.serif": ["Times New Roman", "Liberation Serif"], "mathtext.fontset": "stix",
    "font.size": TEXT, "axes.labelsize": TEXT, "axes.titlesize": TEXT, "xtick.labelsize": TICK, "ytick.labelsize": TICK,
    "legend.fontsize": TICK, "axes.linewidth": 0.8, "xtick.major.width": 0.8, "ytick.major.width": 0.8,
    "xtick.major.size": 2.5, "ytick.major.size": 2.5, "axes.spines.top": False, "axes.spines.right": False,
    "axes.edgecolor": INK, "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK, "text.color": INK,
    "legend.frameon": False, "pdf.fonttype": 42, "ps.fonttype": 42, "savefig.dpi": 600, "savefig.bbox": "standard",
    "figure.constrained_layout.use": True, "figure.constrained_layout.h_pad": 0.02,
    "figure.constrained_layout.w_pad": 0.02,
})

# backbone: (direct-output model, statics-head model, marker), grouped by their output form at a fixed pose: a bounded
# hidden state, a piecewise linear map, then a linear path with normalized branches, where the LTI SSM sits beside
# Mamba-2, of which it is the version without selection
BACKBONES = {
    "LSTM": ("lstm", "lstm_head", "s"),
    "ReLU TCN": ("relu_tcn", "relu_tcn_bounded_head", "D"),
    "Transformer": ("transformer", "transformer_bounded_head", "o"),
    "LTI SSM": ("lti_ssm", "lti_ssm_bounded_head", "v"),
    "Mamba-2": ("mamba2", "mamba2_bounded_head", "^"),
}
# Fig. 3: where each group of points is named, (x, y, alignment) in data coordinates of panels (a) and (b).
# The statics model is named right above its stars in (a), where the seeds' stars lie apart, and by a leader in (b),
# where they coincide at d5 = 1.
OUTPUT_LABELS = (((0.9395, 0.55, "right"), (0.9395, 0.80, "right"), (0.8908, 1.09, "left")),
                 ((0.725, 0.435, "left"), (0.905, 1.085, "right"), (0.993, 0.74, "right")))
# The Transformer head whose network also reads the four chamber pressures |p_i|.
CONTROL = "transformer_bounded_magnitude_head"
# Output of each direct model at a fixed pose, read from the architecture (sequence/networks.py): the LSTM reads out a
# bounded hidden state; the ReLU TCN, residual but without normalization, is piecewise linear in its input; the
# Transformer, LTI SSM and Mamba-2 blocks keep a residual path linear in the input beside branches that read the
# normalized input.
OUTPUT_FORM = {
    "M0": "Linear in pressure",
    "transformer": "Linear path,\nnormalized branches",
    "lstm": "Bounded hidden state",
    "mamba2": "Linear path,\nnormalized branches",
    "lti_ssm": "Linear path,\nnormalized branches",
    "relu_tcn": "Piecewise linear",
}


def save(fig, name):
    FIGS.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGS / f"{name}.pdf")
    fig.savefig(FIGS / f"{name}.png")
    plt.close(fig)


def panel_label(ax, text, pad=3):
    """The panel's name above its axes, bold, as "(a) Name"; the figure title names the whole figure. pad (pt) leaves
    room for a key between the name and the axes."""
    ax.set_title(text, loc="left", fontsize=TEXT, fontweight="bold", color=INK, pad=pad)


def number(value):
    """Two decimals below 10 and whole numbers from 10, as the run-6 blow-ups need; a minus sign, not a hyphen."""
    text = f"{value:.2f}" if abs(value) < 10 else f"{value:.0f}"
    return text.replace("-", "\u2212")


def ratio_range(values):
    """'0.47–0.75' over the given values, or one value when both ends print alike."""
    low, high = number(np.min(values)), number(np.max(values))
    return low if low == high else f"{low}–{high}"


def sequence_results():
    """Per model and seed: the strain R² and the four-gauge damage ratios of each held-out payload, with d5(1.3)."""
    ratio = pd.read_csv(RESULTS / "sequence" / "ratio.csv")
    sweep = pd.read_csv(RESULTS / "sequence" / "scaling.csv")
    d5 = sweep[sweep.s == SCALE][["model", "seed", "damage_gain_m5"]].rename(columns={"damage_gain_m5": "d5"})
    return ratio, d5


def cell_style(fc, m):
    """Marker of a damage cell of the statics model: square at 2 Hz, circle at 5 Hz; open at m = 3, filled at m = 5."""
    return dict(marker="s" if fc == 2 else "o", ms=3.6 if fc == 2 else 4.0, mec=STATICS, mew=0.8,
                mfc=STATICS if m == 5 else "white", ls="none")


def draw_crane(a):
    """Side view of the crane at a lift angle of 20 deg and a jib angle of -70 deg on the axes a: the chamber
    pressures of the lift and jib cylinders and the two boom inclinations are the inputs, gauges 1, 4, 5 (lift boom)
    and 2 (jib) the reference. The jib-cylinder linkage is schematic."""
    a1, a2 = np.deg2rad(20 - crane.INCL1_OFFSET), np.deg2rad(-70)
    def lift(p):
        return crane.rotate(np.array([a1]), np.asarray(p, float))[0]

    j2 = lift(crane.J2)

    def tilt(p):
        return j2 + crane.rotate(np.array([a2]), np.asarray(p, float))[0]

    a.set_aspect("equal", adjustable="datalim")
    a.axis("off")

    base = -1.25  # the pillar is cut short of its 1.75 m
    a.plot([0.08, 0.05, -0.05, -0.08], [base, 0, 0, base], color=INK, lw=1.0)
    a.plot([-0.3, 0.45], [base, base], color=INK, lw=1.6)
    a.plot(*np.array([lift((-0.12, 0)), lift(crane.J2 + (0.06, 0))]).T, color=INK, lw=3.4, solid_capstyle="round")
    a.plot(*np.array([j2, tilt((0.12, 0.30))]).T, color=INK, lw=1.0)
    a.plot(*np.array([tilt((-0.15, 0.30)), tilt((1.75, 0.30))]).T, color=INK, lw=2.8, solid_capstyle="round")
    tip = tilt(crane.TIP)
    a.plot(*np.array([tilt((1.75, 0.30)), tip]).T, color=INK, lw=1.8, solid_capstyle="round")  # extension
    a.plot([tip[0], tip[0]], [tip[1], tip[1] - 0.18], color=INK, lw=0.8)
    a.add_patch(plt.Circle((tip[0], tip[1] - 0.28), 0.10, color=MUTED, zorder=3))

    rod = lift(crane.LIFT_ROD_PIN)
    pillar_pin = np.asarray(crane.PILLAR_PIN, float)
    a.plot(*np.array([pillar_pin, rod]).T, color=MUTED, lw=2.6, solid_capstyle="butt")
    jib_cylinder = lift((0.55, 0.23)), lift((2.60, 0.23))
    a.plot(*np.array(jib_cylinder).T, color=MUTED, lw=2.3, solid_capstyle="butt")
    a.plot(*np.array([jib_cylinder[1], tilt((-0.10, 0.30))]).T, color=INK, lw=0.9)
    a.plot(*np.array([lift((0.55, 0.0)), jib_cylinder[0]]).T, color=INK, lw=1.0)  # its bracket on the lift boom
    a.plot([0.06, pillar_pin[0]], [pillar_pin[1]] * 2, color=INK, lw=1.0)  # bracket of the cylinder base
    for p in (np.zeros(2), pillar_pin, rod, j2, jib_cylinder[0]):
        a.plot(*p, "o", ms=3.4, mfc="white", mec=INK, mew=0.8, zorder=4)

    def note(xy, text, at, ha="left"):
        a.annotate(text, xy, xytext=at, fontsize=TEXT, ha=ha, va="center", linespacing=1.15,
                   arrowprops=dict(arrowstyle="-", lw=0.6, color=INK, shrinkA=1.5, shrinkB=1))

    gauge_lift, gauge_jib = lift((0.745, 0.0)), tilt(crane.JIB_SECTION)
    incl1, incl2 = lift((1.20, 0.06)), tilt((0.75, 0.38))
    gauge = dict(marker="s", ms=5.0, color=INK, mec="white", mew=0.6)
    inclinometer = dict(marker="D", ms=4.6, mfc="white", mec=INK, mew=1.0)
    for p in (gauge_lift, gauge_jib):
        a.plot(*p, **gauge, zorder=5)
    for p in (incl1, incl2):
        a.plot(*p, **inclinometer, zorder=5)
    note((pillar_pin + rod) / 2, "Lift cylinder", (0.55, -0.98))
    note((jib_cylinder[0] + jib_cylinder[1]) / 2, "Jib cylinder", (0.75, 1.55), ha="center")
    note(gauge_lift, "Gauges 1, 4, 5", (0.55, -0.32))
    note(incl1, "$\\theta_1$", (2.35, -0.10))
    note(gauge_jib, "Gauge 2", (3.45, 1.12))
    note(incl2, "$\\theta_2$", (3.75, 0.38))
    a.text(tip[0], tip[1] - 0.48, "Payload", ha="center", va="top", fontsize=TEXT)
    a.plot(-0.45, -1.72, **inclinometer)
    a.text(-0.30, -1.72, "Inclinometer", fontsize=TEXT, va="center")
    a.plot(1.75, -1.72, **gauge)
    a.text(1.90, -1.72, "Strain gauge", fontsize=TEXT, va="center")
    a.update_datalim([(-0.6, -1.9), (4.4, 1.7)])
    a.margins(0.01)


def box(ax, x, y, w, h, text, ec=INK):
    """A rounded box in mm with the text centred on its letters. va="center" centres the line box, which keeps a
    descender's depth below the baseline even where no letter descends, so the text is lowered by half that depth."""
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.8", fc="white", ec=ec, lw=0.9,
                                zorder=2))
    lowered = offset_copy(ax.transData, fig=ax.figure, y=-0.11 * TEXT, units="points")
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=TEXT, linespacing=1.2, zorder=3,
            transform=lowered)


def arrow(ax, p, q, color=INK, style="-|>", connection="arc3"):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle=f"{style},head_length=2.0,head_width=1.1", mutation_scale=1,
                                 lw=0.9, color=color, shrinkA=0, shrinkB=0, connectionstyle=connection, zorder=3))


def overview():
    """Fig. 1 (full width) What is measured and the three strain estimates.
    (a) The crane: the four chamber pressures of the two cylinders and the two boom inclinations are the inputs, the
    strain gauges the reference. (b) The statics model writes the strain at a fixed pose as linear in the pressures
    with pose-dependent coefficients; a sequence network either outputs the strain directly or, as the statics head,
    reads only the inclinations and the normalized pressures p/|p| and outputs coefficients G and a pose term H that the
    pressures multiply outside the network. Eq. (1) and section 2.3 define the damage test that scores them."""
    W, H = 160, 57  # the lanes and boxes below are placed for this size, in mm
    fig = plt.figure(figsize=(W * MM, H * MM), layout="none")
    ax = fig.add_axes((0, 0, 1, 1))
    ax.set_xlim(0, W)
    ax.set_ylim(0, H)
    ax.axis("off")
    top = H - 1.5
    title = {"fontsize": TEXT, "weight": "bold", "va": "top"}

    ax.text(1, top, "(a) Crane and sensors", **title)
    crane_axes = fig.add_axes((0.0, 4 / H, 64 / W, 47 / H))  # the crane fills 64 mm of width at 47 mm of height
    draw_crane(crane_axes)

    x0 = 68
    ax.text(x0, top, "(b) Strain estimates", **title)
    lanes = {"Statics model": (42, STATICS), "Direct output of a sequence network": (27, DIRECT),
             "Statics head of the same network": (12, HEAD)}
    half = 4.5  # half the height of a lane's boxes
    for name, (y, color) in lanes.items():
        ax.text(x0, y + half + 0.8, name, fontsize=TEXT, weight="bold", color=color, va="bottom")
        box(ax, x0, y - half, 12, 2 * half, "$p$, $\\theta$")
    y = lanes["Statics model"][0]
    arrow(ax, (x0 + 12, y), (x0 + 16, y))
    box(ax, x0 + 16, y - half, 72, 2 * half, "$\\varepsilon_j = \\Sigma_i\\, g_{ij}(\\theta)\\, p_i + h_j(\\theta)$",
        ec=STATICS)
    y = lanes["Direct output of a sequence network"][0]
    arrow(ax, (x0 + 12, y), (x0 + 16, y))
    box(ax, x0 + 16, y - half, 72, 2 * half, "Network outputs $\\varepsilon_j$", ec=DIRECT)
    y = lanes["Statics head of the same network"][0]
    arrow(ax, (x0 + 12, y), (x0 + 23, y), color=HEAD)
    ax.text(x0 + 17.5, y + 0.9, "$\\theta$, $p/|p|$", fontsize=TEXT, ha="center", va="bottom", color=HEAD)
    box(ax, x0 + 23, y - half, 26, 2 * half, "Network\noutputs $G_{ij}$, $H_j$", ec=HEAD)
    arrow(ax, (x0 + 49, y), (x0 + 54, y), color=HEAD)
    box(ax, x0 + 54, y - half, 34, 2 * half, "$\\varepsilon_j = \\Sigma_i\\, G_{ij}\\, p_i + H_j$", ec=HEAD)
    arrow(ax, (x0 + 6, y - half), (x0 + 71, y - half), color=HEAD, connection="arc3,rad=0.1")
    ax.text(x0 + 38.5, y - half - 5.5, "Pressure bypass", fontsize=TEXT, ha="center", va="center", color=HEAD)

    save(fig, "overview")


def validation():
    """Fig. 2 Accuracy and calibration effort of the statics model. (a) Four-gauge damage ratio with each payload held
    out of calibration, per payload and over all step or all trajectory runs; the band marks +-10 %, the dotted lines
    +-20 %. (b) Share of groups of 30 calibrations, each on K runs spread over three payloads, that meet the calibration
    criterion (statics.calibration.converged: median within +-10 % and at least 90 % of the 30 within +-20 %, in all
    four cells), picked from 150 fresh draws per K; the bar spans the two fresh draw sets (post hoc,
    statics.fresh_draws)."""
    per_payload = pd.read_csv(RESULTS / "statics" / "ratio_payload.csv")
    per_mode = pd.read_csv(RESULTS / "statics" / "ratio.csv")
    pass_rate = pd.read_csv(RESULTS / "statics" / "fresh_draws_summary.csv")
    offsets = dict(zip(CELLS, (-0.27, -0.09, 0.09, 0.27)))

    fig, (a, b) = plt.subplots(2, 1, figsize=(COLUMN, 68 * MM), height_ratios=(1.45, 1))
    fig.get_layout_engine().set(hspace=0.16)  # room between (a)'s group labels and (b)'s name
    a.axhspan(0.9, 1.1, color=BAND, lw=0, zorder=0)
    for level in (0.8, 1.2):
        a.axhline(level, color=MUTED, lw=0.6, ls=(0, (1, 1.5)), zorder=1)
    a.axhline(1.0, color=MUTED, lw=0.7, zorder=1)
    a.set_ylim(0.69, 1.38)
    # the calibration criterion's two intervals, labelled once at the right end of their upper lines
    intervals = a.twinx()
    intervals.set_ylim(a.get_ylim())
    intervals.set_yticks([1.1, 1.2], ["±10 %", "±20 %"])
    intervals.tick_params(length=0, pad=1.5)
    intervals.spines[:].set_visible(False)
    a.set_ylabel("Damage ratio")

    payloads = sorted(per_payload.payload.unique())
    groups = ([(str(P), x, per_payload[per_payload.payload == P]) for x, P in enumerate(payloads)]
              + [(mode.capitalize(), len(payloads) + 0.7 + 1.35 * k, per_mode[per_mode["mode"] == mode])
                 for k, mode in enumerate(("step", "trajectory"))])
    for _, x, rows in groups:
        for fc, m in CELLS:
            value = rows[(rows.fc == fc) & (rows.m == m)].ratio.item()
            a.plot(x + offsets[fc, m], value, zorder=3, **cell_style(fc, m))
    a.set_xticks([x for _, x, _ in groups], [label for label, _, _ in groups])
    a.set_xlim(-0.5, groups[-1][1] + 0.75)
    a.axvline(len(payloads) - 0.2, color=GRID, lw=0.6)
    for text, x in (("Held-out payload (kg)", (len(payloads) - 1) / 2), ("Run type", len(payloads) + 1.375)):
        a.annotate(text, (x, 0), xycoords=("data", "axes fraction"), xytext=(0, -12), textcoords="offset points",
                   ha="center", va="top", fontsize=TEXT)
    a.tick_params(axis="x", length=0)
    # the key sits at the top right of (a), between the panel's name and the axes, 3 pt above the axes
    by_row = [CELLS[k] for k in (0, 2, 1, 3)]  # the key fills its columns top to bottom; rows follow each cluster
    handles = [Line2D([], [], **cell_style(fc, m)) for fc, m in by_row]
    key = a.legend(handles, [f"{fc} Hz, $m$ = {m}" for fc, m in by_row], ncol=2, loc="lower right",
                   bbox_to_anchor=(1, 1), bbox_transform=offset_copy(a.transAxes, fig=fig, y=3, units="points"),
                   borderpad=0, borderaxespad=0, handlelength=1, handletextpad=0.6, columnspacing=1.2)
    fig.draw_without_rendering()
    # the name's baseline 6 pt above the key, so that its descenders clear the key's top row by about 4 pt
    panel_label(a, "(a) Held-out damage ratio", pad=3 + key.get_window_extent().height * 72 / fig.dpi + 6)

    rate = pass_rate.groupby("calibration_runs").pass_rate_30.agg(["min", "max"]) * 100
    for K, (low, high) in rate.iterrows():
        b.plot([K, K], [low, high], color=STATICS, lw=1.0, marker="_", ms=5, mew=1.0)
    b.set_ylim(0, 105)
    b.set_yticks([0, 50, 100])
    b.set_xticks(rate.index)
    b.set_xlim(rate.index[0] - 2.5, rate.index[-1] + 2.5)
    b.set_xlabel("Gauged calibration runs $K$")
    b.set_ylabel("Passing (%)")
    b.axvline(20, color=MUTED, lw=0.6, ls=(0, (1, 1.5)), zorder=0)
    b.text(20.6, 8, "Selected $K$", fontsize=TICK, va="bottom")
    first = rate.iloc[0]
    b.annotate("Two draw sets", (rate.index[0] + 0.3, first.mean()), xytext=(rate.index[0] + 1.6, first.mean()),
               fontsize=TICK, va="center", arrowprops=dict(arrowstyle="-", lw=0.6, color=INK, shrinkA=1, shrinkB=0))
    panel_label(b, "(b) Calibration runs")
    save(fig, "validation")


def head_effect():
    """Fig. 3 Direct outputs versus statics heads: for each backbone and seed, the direct output (gray)
    and the statics head (blue) trained on the same runs, joined in (b), and the statics model fitted on those runs
    (ink star).
    y: damage ratio on the held-out 278 kg runs (four gauges, fc 5 Hz, m = 5). x: (a) lift-boom strain R² of the
    models trained with 95 kg and with 180 kg held out, averaged over the two, for the same seed; (b) the damage gain
    d5 when the pressures of 180 kg training runs are scaled by s = 1.3, which is 1 for the statics model by
    definition."""
    ratio, d5 = sequence_results()
    near = ratio[ratio.fold.isin([95, 180])].groupby(["model", "seed"]).R2_lift.mean().rename("r2_near").reset_index()
    heavy = ratio[ratio.fold == 278][["model", "seed", "all_m5"]]
    points = heavy.merge(near, on=["model", "seed"]).merge(d5, on=["model", "seed"], how="left")
    points.loc[points.model == "M0", "d5"] = 1.0  # d5 is relative to the statics model

    W, H = 80, 76  # mm; the axes are placed by hand so that the legend of shapes sits above both panels
    fig = plt.figure(figsize=(W * MM, H * MM), layout="none")
    axes = [fig.add_axes((14 / W, bottom / H, 63 / W, 19 / H)) for bottom in (46.5, 10)]
    for ax, x, label in zip(axes, ("r2_near", "d5"), ("Strain $R^2$, mean of 95 kg and 180 kg held out",
                                                       f"Damage gain $d_5$ at $s$ = {SCALE}")):
        ax.axhspan(*ALLOWANCE_BAND, color=BAND, lw=0, zorder=0)
        ax.axhline(1.0, color=MUTED, lw=0.7, zorder=0)
        for backbone, (direct, head, marker) in BACKBONES.items():
            if x == "d5":  # joining the pairs in (a) would only cross: the R² of both outputs barely differ
                pair = points[points.model.isin([direct, head])].pivot(index="seed", columns="model",
                                                                       values=[x, "all_m5"])
                for seed in pair.index:
                    ax.plot(pair.loc[seed, (x, [direct, head])], pair.loc[seed, ("all_m5", [direct, head])],
                            color=LIGHT, lw=0.75, zorder=1)
            for model, color in ((direct, DIRECT), (head, HEAD)):
                r = points[points.model == model]
                ax.plot(r[x], r.all_m5, ls="none", marker=marker, ms=4.2, mfc=color, mec="white", mew=0.4, zorder=3)
        statics = points[points.model == "M0"]
        ax.plot(statics[x], statics.all_m5, ls="none", marker="*", ms=7.5, mfc=STATICS, mec="white", mew=0.4, zorder=5)
        ax.set_ylim(0.35, 1.27)  # room above the band for its name
        ax.set_yticks([0.4, 0.6, 0.8, 1.0])
        ax.set_xlabel(label)
        ax.set_ylabel("278 kg damage ratio")
    axes[0].set_xlim(0.89, 0.94)
    axes[1].set_xlim(0.66, 1.03)
    panel_label(axes[0], "(a) Strain accuracy")
    panel_label(axes[1], "(b) Damage gain")
    # Each group named where it lies (data coordinates of the label's anchor), and the allowance band once.
    for ax, labels in zip(axes, OUTPUT_LABELS):
        direct = "Direct\noutputs" if ax is axes[0] else "Direct outputs"
        for text, (x, y, ha), color in zip((direct, "Statics heads"), labels, (DIRECT, HEAD)):
            ax.text(x, y, text, ha=ha, va="center", fontsize=TICK, color=color, fontweight="bold")
        x, y, ha = labels[2]
        star = statics.iloc[0]
        ax.annotate("Statics model", (star.r2_near if ax is axes[0] else star.d5, star.all_m5), xytext=(x, y),
                    ha=ha, va="center", fontsize=TICK, color=STATICS, fontweight="bold",
                    arrowprops=None if ax is axes[0] else dict(arrowstyle="-", lw=0.6, color=STATICS, shrinkA=1,
                                                               shrinkB=1.5),
                    zorder=6)  # the leader runs over the heads' markers to the star
    low, high = ALLOWANCE_BAND
    axes[0].text(0.9398, 1.21, f"Allowance band [{low}, {high}]", ha="right", va="center", fontsize=TICK)
    axes[1].text(0.67, 1.21, "Lines: same model and seed", ha="left", va="center", fontsize=TICK, color=MUTED)
    axes[1].axvline(1.0, color=MUTED, lw=0.7, zorder=0)  # d5 = 1: the output grows as much as the statics model's
    shapes = [Line2D([], [], ls="none", marker=marker, ms=4.2, mfc=MUTED, mec=MUTED, mew=0.4)
              for _, _, marker in BACKBONES.values()]
    fig.legend(shapes, list(BACKBONES), ncol=len(shapes), loc="upper center", bbox_to_anchor=(0.5, (H - 0.5) / H),
               handlelength=0.7, handletextpad=0.1, columnspacing=0.35, borderaxespad=0, borderpad=0)
    save(fig, "head_effect")


def write_table(name, rows, columns):
    """In a table the manuscript gives two header rows, the columns and the first row form them; there "<" joins a
    cell to the one on its left and "^" to the one above, as the HWP build merges them, so a label can head a group of
    columns."""
    TABLES.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows, columns=columns).to_csv(TABLES / f"{name}.csv", index=False)


def table1():
    """Table 1 Runs of each payload by type, the supply pressure of its step runs, and the median same-pose
    lift-cylinder force relative to 180 kg (data/force_ratio.csv). Two header rows; "<" and "^" join cells."""
    runs = pd.read_csv(RESULTS / "statics" / "run_damage.csv").drop_duplicates("run")
    force = pd.read_csv(RESULTS / "data" / "force_ratio.csv").set_index("payload").ratio_p50
    rows = []
    for payload, group in runs.groupby("payload"):
        step = group[group["mode"] == "step"]
        supply = sorted(step.supply_pressure.unique())
        rows.append((f"{payload} kg", len(step), len(group) - len(step),
                     f"{supply[0]}" if len(supply) == 1 else f"{supply[0]}–{supply[-1]}", f"{force[payload]:.2f}"))
    write_table("table1", [("^", "Step", "Trajectory", "^", "^")] + rows,
                ["Payload", "Runs", "<", "Supply (bar)", "Force ratio"])


def table2():
    """Table 2 The direct outputs against the statics model: output form at a fixed pose (read from the
    architecture), the seed-median lift-boom strain R² with 95 kg and with 180 kg held out (the accuracy condition's
    quantity), the strain R² and the four-gauge damage ratio at m = 5 on the held-out 278 kg runs and on its 18 step
    runs at the training supply pressure of 90 bar, and the damage gain d5(1.3) (min-max over three seeds)."""
    ratio, d5 = sequence_results()
    median = pd.read_csv(RESULTS / "sequence" / "table_backbones.csv").set_index("model")
    heavy = ratio[ratio.fold == 278]
    rows, previous_form = [], None
    for label, model in [("Statics model", "M0")] + [(b, direct) for b, (direct, _, _) in BACKBONES.items()]:
        r = heavy[heavy.model == model]
        form = "^" if OUTPUT_FORM[model] == previous_form else OUTPUT_FORM[model]  # one cell over a shared form
        previous_form = OUTPUT_FORM[model]
        rows.append((label, form, f"{median.loc[model, 'R2_lift_95']:.2f}",
                     f"{median.loc[model, 'R2_lift_180']:.2f}", ratio_range(r.R2_lift), ratio_range(r.all_m5),
                     ratio_range(r.all_m5_training_supply),
                     "1" if model == "M0" else ratio_range(d5[d5.model == model].d5)))
    write_table("table2", [("^", "^", "95 kg", "180 kg", "278 kg", "All runs", "90 bar", "^")] + rows,
                ["Model", "Output form", "Strain $R^{2}$, held-out payload", "<", "<",
                 "Damage ratio, 278 kg", "<", "$d_{5}$"])


def table3():
    """Table 3 The statics heads, the Transformer head whose network also reads the pressure magnitude, and the
    statics model: the strain R² on the held-out 278 kg runs; the damage ratio with 95 kg held out, over all 180 kg
    runs and over run 6 alone with 180 kg held out, and over all 278 kg runs and over its 90-bar step runs, in the
    order of Table 2; and the damage gain d5(1.3) (four gauges, fc 5 Hz, m = 5, min-max over three seeds)."""
    ratio, d5 = sequence_results()
    rows = []
    models = ([("Statics model", "M0")] + [(f"{b} head", head) for b, (_, head, _) in BACKBONES.items()]
              + [("Magnitude input", CONTROL)])
    for label, model in models:
        r = {fold: ratio[(ratio.fold == fold) & (ratio.model == model)] for fold in (95, 180, 278)}
        rows.append((label, ratio_range(r[278].R2_lift), ratio_range(r[95].all_m5), ratio_range(r[180].all_m5),
                     ratio_range(r[180].run6_all_m5), ratio_range(r[278].all_m5),
                     ratio_range(r[278].all_m5_training_supply),
                     "1" if model == "M0" else ratio_range(d5[d5.model == model].d5)))
    write_table("table3", [("^", "278 kg", "95 kg", "180 kg", "Run 6", "278 kg", "90 bar", "^")] + rows,
                ["Model", "Strain $R^{2}$", "Damage ratio", "<", "<", "<", "<", "$d_{5}$"])


FIGURES = {"overview": overview, "validation": validation, "head_effect": head_effect, "table1": table1,
           "table2": table2, "table3": table3}

if __name__ == "__main__":
    for name in sys.argv[1:] or FIGURES:
        FIGURES[name]()
