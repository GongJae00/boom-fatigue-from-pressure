"""The paper's figures, written to paper/figs/<name>.pdf and .png (80 mm wide in a column, the overview 160 mm across
both), and its Table 1, written to paper/tables/table1.csv.

    uv run python -m figures.paper [overview force_ratio validation extrapolation table1]

overview       Fig. 1. (a) The crane, its inputs and its gauges; (b) the statics model; (c) the direct output and the
               statics head of a sequence model.
force_ratio    Fig. 2. The same-pose lift force of each payload relative to 180 kg.
validation     Fig. 3. (a) Held-out-payload damage ratio of the statics model; (b) its spread against calibration runs.
extrapolation  Fig. 4. The pressure-scaling damage gain d5(1.3) against the 278 kg damage ratio of the sequence models.
table1         Table 1. Every backbone and output path with its form at a fixed pose, the scaling gains γ(1.3) (the
               code's g) and d5(1.3), and the damage ratios at 278 kg and on run 6.

Every number is read from results/: overview and force_ratio from strain/force_ratio.csv, validation from damage/ratio_payload.csv,
damage/ratio.csv and calibration/fresh_draws*.csv, extrapolation from sequence/ratio.csv, sequence/scaling.csv and
sequence/table_backbones.csv (sequence.table writes the last and joins the first two). The crane is drawn from the
geometry in strain/physics.py. Each function's docstring says what its figure plots.

Style of the journal's two-column page: Times New Roman, 8 pt labels, 7 pt ticks and notes.
Colours keep one meaning across the figures: blue the statics model and its inputs, ink the strain gauges, orange the
sequence models with a direct output, aqua the same backbones with the statics head, gray payloads and references.
Where several damage cells appear, the S-N exponent is the fill (open m = 3, filled m = 5) and the low-pass cutoff the
marker (square 2 Hz, circle 5 Hz).
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from damage.miner import CELLS
from sequence.table import SCALE, TABLE_ROWS, heavy_payload_points
from strain import physics

ROOT = Path(__file__).resolve().parents[1]
RESULTS, FIGS = ROOT / "results", ROOT / "paper" / "figs"
MM = 1 / 25.4
WIDTH = 80 * MM
INK, MUTED, GRID, BAND = "#0b0b0b", "#52514e", "#d9d8d4", "#ecebe7"
BLUE, ORANGE, AQUA, GRAY = "#2a78d6", "#eb6834", "#1baf7a", "#8a8984"
STATICS, GAUGE, DIRECT, HEAD = BLUE, INK, ORANGE, AQUA
plt.rcParams.update({
    "font.family": "serif", "font.serif": ["Times New Roman", "Liberation Serif"], "mathtext.fontset": "stix",
    "font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7,
    "legend.fontsize": 7, "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "xtick.major.size": 2.5, "ytick.major.size": 2.5, "axes.spines.top": False, "axes.spines.right": False,
    "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED, "text.color": INK,
    "legend.frameon": False, "pdf.fonttype": 42, "ps.fonttype": 42, "savefig.dpi": 600, "savefig.bbox": "standard",
    "figure.constrained_layout.use": True, "figure.constrained_layout.h_pad": 0.02,
    "figure.constrained_layout.w_pad": 0.02,
})

BUDGET_RUNS = 20  # the calibration budget the paper reports, marked in Fig. 3(b)
BACKBONE_MARKERS = {"Transformer": "o", "LSTM": "s", "Mamba-2": "^", "LTI SSM": "v", "ReLU TCN": "D",
                    "Homogeneous TCN": "h"}


def save(fig, name):
    FIGS.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGS / f"{name}.pdf")
    fig.savefig(FIGS / f"{name}.png")
    plt.close(fig)


def panel_label(ax, text):
    ax.set_title(text, loc="left", fontsize=7, color=INK, pad=3)


def cell_style(fc, m):
    """Marker of a damage cell of the statics model: square at 2 Hz, circle at 5 Hz; open at m = 3, filled at m = 5."""
    return dict(marker="s" if fc == 2 else "o", ms=3.2 if fc == 2 else 3.6, mec=STATICS, mew=0.8,
                mfc=STATICS if m == 5 else "white", ls="none")


def draw_crane(a, payloads):
    """Side view of the crane at a lift angle of 20 deg and a jib angle of -70 deg on the axes a: the chamber
    pressures of the lift and jib cylinders and the two boom inclinations are the inputs, gauges 1, 4, 5 (lift boom)
    and 2 (jib) the reference. The jib-cylinder linkage is schematic."""
    a1, a2 = np.deg2rad(20 - physics.INCL1_OFFSET), np.deg2rad(-70)
    lift = lambda p: physics.rotate(np.array([a1]), np.asarray(p, float))[0]
    j2 = lift(physics.J2)
    tilt = lambda p: j2 + physics.rotate(np.array([a2]), np.asarray(p, float))[0]
    a.set_aspect("equal", adjustable="datalim")
    a.axis("off")

    base = -1.25  # the pillar is cut short of its 1.75 m
    a.plot([0.08, 0.05, -0.05, -0.08], [base, 0, 0, base], color=GRAY, lw=0.9)
    a.plot([-0.3, 0.45], [base, base], color=GRAY, lw=1.4)
    a.plot(*np.array([lift((-0.12, 0)), lift(physics.J2 + (0.06, 0))]).T, color=INK, lw=3.0, solid_capstyle="round")
    a.plot(*np.array([j2, tilt((0.12, 0.30))]).T, color=GRAY, lw=0.9)
    a.plot(*np.array([tilt((-0.15, 0.30)), tilt((1.75, 0.30))]).T, color=INK, lw=2.4, solid_capstyle="round")
    tip = tilt(physics.TIP)
    a.plot(*np.array([tilt((1.55, 0.337)), tip]).T, color=GRAY, lw=1.4)
    a.plot([tip[0], tip[0]], [tip[1], tip[1] - 0.18], color=GRAY, lw=0.6)
    a.add_patch(plt.Circle((tip[0], tip[1] - 0.28), 0.10, color=GRID, zorder=3))
    a.text(tip[0] + 0.18, tip[1] - 0.28, f"Payload\n{min(payloads)}–{max(payloads)} kg", va="center", fontsize=6.5)

    rod = lift(physics.LIFT_ROD_PIN)
    pillar_pin = np.asarray(physics.PILLAR_PIN, float)
    a.plot(*np.array([pillar_pin, rod]).T, color=STATICS, lw=2.0, solid_capstyle="butt")
    jib_cylinder = lift((0.55, 0.23)), lift((2.60, 0.23))
    a.plot(*np.array(jib_cylinder).T, color=STATICS, lw=1.7, solid_capstyle="butt")
    a.plot(*np.array([jib_cylinder[1], tilt((-0.10, 0.30))]).T, color=GRAY, lw=0.7)
    a.plot([0.06, pillar_pin[0]], [pillar_pin[1]] * 2, color=GRAY, lw=0.9)  # bracket of the cylinder base
    for p in (np.zeros(2), pillar_pin, rod, j2):
        a.plot(*p, "o", ms=2.8, mfc="white", mec=INK, mew=0.6, zorder=4)

    def note(xy, text, offset, ha="left"):
        a.annotate(text, xy, xytext=np.asarray(xy) + offset, fontsize=6.5, ha=ha, va="center",
                   arrowprops=dict(arrowstyle="-", lw=0.5, color=MUTED, shrinkA=1, shrinkB=1.5))

    note((pillar_pin + rod) / 2, "Lift cylinder\n$p_{A1}$, $p_{B1}$", (0.45, -0.05))
    note((jib_cylinder[0] + jib_cylinder[1]) / 2, "Jib cylinder $p_{A2}$, $p_{B2}$", (-0.65, 0.42), ha="center")
    gauge_lift, gauge_jib = lift((0.745, 0.0)), tilt(physics.JIB_SECTION)
    incl1, incl2 = lift((1.20, 0.06)), tilt((0.75, 0.38))
    for p in (gauge_lift, gauge_jib):
        a.plot(*p, "s", ms=3.8, color=GAUGE, mec="white", mew=0.5, zorder=5)
    for p in (incl1, incl2):
        a.plot(*p, "D", ms=3.4, color=STATICS, mec="white", mew=0.5, zorder=5)
    note(gauge_lift, "Gauges 1, 4, 5", (-0.75, 0.42), ha="center")
    note(gauge_jib, "Gauge 2", (0.45, 0.15))
    note(incl1, r"Inclinometer $\theta_1$", (0.25, -0.38))
    note(incl2, r"Inclinometer $\theta_2$", (0.45, -0.12))
    a.update_datalim([(-0.65, 0.0), (4.9, 0.0)])  # room for the labels; the aspect sets the rest of the view
    a.margins(0.02)


def box(ax, x, y, w, h, text, ec=INK, weight="normal"):
    """A rounded box in mm with centred 6.5 pt text."""
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.8", fc="white", ec=ec, lw=0.7,
                                zorder=2))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=6.5, linespacing=1.2, zorder=3,
            weight=weight)


def arrow(ax, p, q, color=INK):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>,head_length=1.6,head_width=0.9", mutation_scale=1, lw=0.7,
                                 color=color, shrinkA=0, shrinkB=0, zorder=3))


def overview():
    """Fig. 1 (full width) What is measured, the statics model, and the two output forms of a sequence model.
    (a) The crane, its inputs and its gauges; (b) the statics model: at a fixed pose the strain is linear in the
    cylinder pressures, with pose-dependent coefficients, and the damage follows by rainflow counting and Miner's rule;
    (c) a sequence network either outputs the strain directly or, as the statics head, outputs coefficients from the
    pose and the pressure ratios that are then multiplied by the pressures."""
    payloads = pd.read_csv(RESULTS / "strain" / "force_ratio.csv").payload
    W, H = 160, 58
    fig = plt.figure(figsize=(W * MM, H * MM), layout="none")
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, W); ax.set_ylim(0, H); ax.axis("off")
    top = H - 2.5
    title = {"fontsize": 7.5, "weight": "bold", "va": "top"}

    ax.text(1, top, "(a) Crane, inputs and gauges", **title)
    crane = fig.add_axes([0.0, 0.02, 56 / W, (H - 9) / H])
    draw_crane(crane, list(payloads))

    x0 = 60
    ax.text(x0, top, "(b) Statics model", **title)
    box(ax, x0, 40, 22, 8, "Cylinder pressures\n$p_{A1}, p_{B1}, p_{A2}, p_{B2}$", ec=STATICS)
    box(ax, x0 + 25, 40, 20, 8, "Boom inclinations\n$\\theta_1, \\theta_2$", ec=STATICS)
    arrow(ax, (x0 + 11, 40), (x0 + 11, 33))
    arrow(ax, (x0 + 35, 40), (x0 + 35, 33))
    box(ax, x0, 22, 45, 11, "Strain at gauge $j$\n$\\varepsilon_j = \\Sigma_i\\, g_{ij}(\\theta)\\, p_i + h_j(\\theta)$")
    arrow(ax, (x0 + 22.5, 22), (x0 + 22.5, 18))
    box(ax, x0, 10, 45, 8, "Rainflow counting and Miner's rule\nDamage $D$")
    ax.text(x0 + 22.5, 6.5, "$g$ and $h$ calibrated on gauged runs", ha="center", va="center", fontsize=6.3,
            color=MUTED)

    x1 = 111
    ax.text(x1, top, "(c) Sequence models", **title)
    box(ax, x1, 40, 47, 8, "Pressures $p$ and inclinations $\\theta$ over time")
    arrow(ax, (x1 + 11, 40), (x1 + 11, 34))
    arrow(ax, (x1 + 36, 40), (x1 + 36, 34))
    box(ax, x1, 24, 22, 10, "Sequence network\noutputs the strain", ec=DIRECT)
    box(ax, x1 + 25, 24, 22, 10, "Same network reads\n$\\theta$ and $p/|p|$ only,\noutputs $G$ and $H$", ec=HEAD)
    arrow(ax, (x1 + 11, 24), (x1 + 11, 18))
    arrow(ax, (x1 + 36, 24), (x1 + 36, 18))
    box(ax, x1, 10, 22, 8, "Direct output\nstrain $\\varepsilon$", ec=DIRECT)
    box(ax, x1 + 25, 10, 22, 8, "Statics head\n$\\varepsilon = \\Sigma\\, G\\, p + H$", ec=HEAD)
    ax.text(x1 + 11, 6.5, "Grows less with pressure", ha="center", va="center", fontsize=6.3, color=DIRECT)
    ax.text(x1 + 36, 6.5, "Linear in pressure at a fixed\npose and pressure ratio", ha="center", va="center",
            fontsize=6.3, color=HEAD, linespacing=1.15)
    save(fig, "overview")


def force_ratio():
    """Fig. 2 Same-pose lift-cylinder force of each payload: net lift-cylinder force over the median 180 kg force in the
    same pose (boxes: quartiles, whiskers: 10-90 %; the 180 kg row is the spread within one pose), with the dashed line
    at s = 1.3, the pressure scale of the scaling test in Fig. 4."""
    F = pd.read_csv(RESULTS / "strain" / "force_ratio.csv").sort_values("payload", ascending=False)
    fig, b = plt.subplots(figsize=(WIDTH, 30 * MM))
    stats = [dict(med=r.ratio_p50, q1=r.ratio_p25, q3=r.ratio_p75, whislo=r.ratio_p10, whishi=r.ratio_p90, fliers=[])
             for r in F.itertuples()]
    heavy = (F.payload > F.reference_payload).values
    boxes = b.bxp(stats, orientation="horizontal", widths=0.55, patch_artist=True, showfliers=False,
                  medianprops=dict(color=INK, lw=1.0), whiskerprops=dict(color=MUTED, lw=0.7),
                  capprops=dict(color=MUTED, lw=0.7), boxprops=dict(lw=0.7))
    for patch, is_heavy in zip(boxes["boxes"], heavy):
        patch.set(facecolor=GRID if is_heavy else "white", edgecolor=INK if is_heavy else MUTED)
    b.set_yticks(range(1, len(F) + 1), [f"{p} kg" for p in F.payload])
    b.axvline(1.0, color=MUTED, lw=0.5, zorder=0)
    b.axvline(SCALE, color=INK, lw=0.7, ls=(0, (3, 2)), zorder=0)
    b.text(SCALE + 0.01, len(F) + 0.45, f"Scaling test, $s$ = {SCALE}", fontsize=7, va="center")
    b.set_ylim(0.4, len(F) + 0.75)
    b.set_xlim(0.6, 1.5)
    b.tick_params(axis="y", length=0)
    b.spines["left"].set_visible(False)
    b.set_xlabel(f"Lift-cylinder force / {F.reference_payload.iloc[0]} kg force in the same pose")
    save(fig, "force_ratio")


def validation():
    """Fig. 3 Accuracy and calibration effort of the statics model: four-gauge damage ratio (a) with each payload held
    out of calibration, per payload and over all step or all trajectory runs, and (b) for maps calibrated on K runs
    spread over three payloads (median and 5-95 % of 300 draws). The band marks +-10 %, the dotted lines +-20 %, and the
    note at K = 20 the share of fresh 30-draw sets that meet the convergence criterion.

    Criterion (damage.ratio.converged): median within +-10 % and 90 % of draws within +-20 % in all four (fc, m) cells;
    pass rates over the two draw seeds of calibration.fresh_draws."""
    per_payload = pd.read_csv(RESULTS / "damage" / "ratio_payload.csv")
    per_mode = pd.read_csv(RESULTS / "damage" / "ratio.csv")
    draws = pd.read_csv(RESULTS / "calibration" / "fresh_draws.csv")
    summary = pd.read_csv(RESULTS / "calibration" / "fresh_draws_summary.csv")
    offsets = dict(zip(CELLS, (-0.27, -0.09, 0.09, 0.27)))
    low, high = 0.72, 1.38

    fig, (a, b) = plt.subplots(2, 1, figsize=(WIDTH, 56 * MM))
    for ax in (a, b):
        ax.axhspan(0.9, 1.1, color=BAND, lw=0, zorder=0)
        ax.axhline(1.0, color=MUTED, lw=0.5, zorder=1)
        ax.set_ylim(low, high)
        ax.set_ylabel("Damage ratio")

    payloads = sorted(per_payload.payload.unique())
    groups = ([(f"{P} kg", x, per_payload[per_payload.payload == P]) for x, P in enumerate(payloads)]
              + [(mode.capitalize(), len(payloads) + 0.6 + k, per_mode[per_mode["mode"] == mode])
                 for k, mode in enumerate(("step", "trajectory"))])
    for _, x, rows in groups:
        for fc, m in CELLS:
            value = rows[(rows.fc == fc) & (rows.m == m)].ratio.item()
            a.plot(x + offsets[fc, m], value, zorder=3, **cell_style(fc, m))
    a.set_xticks([x for _, x, _ in groups], [label for label, _, _ in groups])
    a.set_xlim(-0.5, groups[-1][1] + 0.5)
    a.axvline(len(payloads) - 0.2, color=GRID, lw=0.6)
    for text, x in (("Held-out payload", (len(payloads) - 1) / 2), ("All payloads", len(payloads) + 1.1)):
        a.annotate(text, (x, 0), xycoords=("data", "axes fraction"), xytext=(0, -13), textcoords="offset points",
                   ha="center", va="top", fontsize=8)
    a.tick_params(axis="x", length=0)
    handles = [Line2D([], [], **cell_style(fc, m)) for fc, m in CELLS]
    a.legend(handles, [f"$f_c$ = {fc} Hz, $m$ = {m}" for fc, m in CELLS], ncol=2, loc="upper right", handletextpad=0.2,
             columnspacing=0.8, borderaxespad=0.2)
    panel_label(a, "(a)")

    sizes = sorted(draws.calibration_runs.unique())
    spacing = sizes[1] - sizes[0]
    passing = summary[summary.calibration_runs == BUDGET_RUNS].pass_rate_30
    b.text(BUDGET_RUNS, high - 0.02, f"$K$ = {BUDGET_RUNS}: {100 * passing.min():.0f}–{100 * passing.max():.0f} % of 30-draw sets pass",
           ha="center", va="top", fontsize=7)
    for level in (0.8, 1.2):
        b.axhline(level, color=MUTED, lw=0.5, ls=(0, (1, 1.5)), zorder=1)
    for (K, fc, m), ratio in draws.groupby(["calibration_runs", "fc", "m"]).ratio:
        x = K + offsets[fc, m] * spacing
        b.vlines(x, ratio.quantile(0.05), ratio.quantile(0.95), color=STATICS, lw=0.8, zorder=2)
        b.plot(x, ratio.median(), zorder=3, **cell_style(fc, m))
    b.set_xticks(sizes)
    for tick, K in zip(b.get_xticklabels(), sizes):
        if K == BUDGET_RUNS:
            tick.set(fontweight="bold", color=INK)
    b.set_xlim(sizes[0] - spacing / 2, sizes[-1] + spacing / 2)
    b.set_xlabel("Gauged calibration runs $K$")
    panel_label(b, "(b)")
    save(fig, "validation")


def extrapolation():
    """Fig. 4 Damage growth d5 of each sequence model relative to the statics model when only the pressures of in-range
    180 kg runs are scaled by s = 1.3, against its damage ratio on the held-out 278 kg runs (four gauges, fc 5 Hz,
    m = 5), one point per backbone and seed. The direct models under-predict in the order of d5, and with the statics
    head every backbone lies near the statics model.

    Chronos-2, a frozen forecasting encoder outside the paper's five backbones (its direct output fails the in-range
    gate), is not shown; rho is the Spearman correlation over the 15 direct points with d5 from the reselected sweep set
    (0.86; 0.80 with the pre-registered set, which includes run 6; results/sequence/ranking.csv)."""
    table = pd.read_csv(RESULTS / "sequence" / "table_backbones.csv")
    points = heavy_payload_points()
    points = points[points.model.isin(table[table.in_range_gate & (table.backbone != "Chronos-2")].model)]
    labels = points.model.map(TABLE_ROWS)
    points["backbone"], points["output"] = labels.str[0], labels.str[1]
    direct = points[points.output == "direct"]
    head = points[points.output == "head"]
    homogeneous = points[points.output == "degree one"]
    m0 = pd.read_csv(RESULTS / "sequence" / "ratio.csv")
    m0 = m0[(m0.model == "M0") & (m0.fold == 278)].all_m5
    m0_gain = pd.read_csv(RESULTS / "sequence" / "scaling.csv")
    m0_gain = m0_gain[(m0_gain.model == "M0") & (m0_gain.s == SCALE)].damage_gain_m5.item()

    fig, ax = plt.subplots(figsize=(WIDTH, 56 * MM))
    for rows, color in ((direct, DIRECT), (head, HEAD)):
        for backbone, r in rows.groupby("backbone"):
            ax.plot(r.d5, r.all_m5, ls="none", marker=BACKBONE_MARKERS[backbone], ms=4.2, mfc=color, mec="white",
                    mew=0.4, zorder=3)
    ax.plot(homogeneous.d5, homogeneous.all_m5, ls="none", marker=BACKBONE_MARKERS["Homogeneous TCN"], ms=4.4,
            mfc="white", mec=GRAY, mew=0.9, zorder=3)
    ax.plot([m0_gain] * len(m0), m0, ls="none", marker="*", ms=7, mfc=STATICS, mec="white", mew=0.4, zorder=4)

    shapes = [Line2D([], [], ls="none", marker=BACKBONE_MARKERS[backbone], ms=4.2, mfc="none", mec=MUTED, mew=0.8)
              for backbone in BACKBONE_MARKERS if backbone != "Homogeneous TCN"]
    backbones = ax.legend(shapes, [backbone for backbone in BACKBONE_MARKERS if backbone != "Homogeneous TCN"],
                          ncol=2, loc="upper left", handletextpad=0.2, columnspacing=0.8, borderaxespad=0.2)
    ax.add_artist(backbones)
    paths = [Line2D([], [], ls="none", marker="o", ms=4.2, mfc=DIRECT, mec="white"),
             Line2D([], [], ls="none", marker="o", ms=4.2, mfc=HEAD, mec="white"),
             Line2D([], [], ls="none", marker=BACKBONE_MARKERS["Homogeneous TCN"], ms=4.4, mfc="white", mec=GRAY,
                    mew=0.9),
             Line2D([], [], ls="none", marker="*", ms=7, mfc=STATICS, mec="white")]
    ax.legend(paths, ["Direct output", "Statics head", "Homogeneous TCN", "Statics model"], loc="lower right",
              handletextpad=0.3, borderaxespad=0.2)
    rho = spearmanr(direct.d5, direct.all_m5).statistic
    ax.text(0.02, 0.03, f"Direct output, {len(direct)} points:\nSpearman $\\rho$ = {rho:.2f}", transform=ax.transAxes,
            ha="left", va="bottom", fontsize=7)
    ax.set_ylim(0.3, 1.1)
    ax.set_xlabel(f"Damage gain at $s$ = {SCALE}, $d_5$")
    ax.set_ylabel("278 kg damage ratio, $m$ = 5")
    ax.grid(color=GRID, lw=0.4)
    ax.set_axisbelow(True)
    save(fig, "extrapolation")


def ratio_range(lo, hi):
    """'0.47–0.51', or one value when both ends round alike; two decimals below 10, whole numbers above, as the run-6
    blow-ups need."""
    low, high = (f"{lo:.2f}", f"{hi:.2f}") if hi < 10 else (f"{lo:.1f}", f"{hi:.0f}")
    return low if low == high else f"{low}–{high}"


# Form of each output path at a fixed pose, read from the architecture (sequence/models.py, sequence/networks.py), not
# measured: the pre-norm Transformer and SSM blocks keep an affine path readout(embed(x)) beside bounded branches, the
# LSTM reads out a bounded state, the ReLU TCN is piecewise linear, and Chronos-2 rescales each window.
OUTPUT_FORM = {"statics": "coefficients × p + pose", "head": "coefficients × p + pose",
               "degree one": "∝ p + pose"}
DIRECT_FORM = {"Transformer": "linear path + branches", "LSTM": "gated state, no linear path",
               "Mamba-2": "linear path + branches", "LTI SSM": "linear path + branches",
               "ReLU TCN": "piecewise linear", "Chronos-2": "scale-invariant"}


def table1():
    """Table 1 Form of each output at a fixed pose (read from the architecture), the gains of the
    pressure-scaling test (γ(1.3), the code's g, and d5(1.3)), and the damage ratio at m = 5 of the held-out 278 kg
    payload and of run 6 (min–max over three seeds; run 6 from the models with 180 kg held out). Chronos-2's direct
    output fails the in-range gate."""
    rows = pd.read_csv(RESULTS / "sequence" / "table_backbones.csv").set_index("model")
    gain = pd.read_csv(RESULTS / "sequence" / "scaling.csv")
    gain = gain[gain.s == SCALE].groupby("model").g.agg(["min", "max"])
    table = []
    for model, (backbone, output) in TABLE_ROWS.items():
        r = rows.loc[model]
        form = DIRECT_FORM[backbone] if output == "direct" else OUTPUT_FORM[output]
        label = {"statics": "–", "degree one": "direct", "direct": "direct", "head": "head"}[output]
        if model == "lstm_head":
            label = "head†"
        r2 = (min(r["R2_lift_95"], r["R2_lift_180"]), max(r["R2_lift_95"], r["R2_lift_180"]))
        table.append((backbone if output in ("statics", "direct", "degree one") else "", label, form,
                      ratio_range(*r2) if r2[0] >= 0 else "< 0",
                      ratio_range(gain.loc[model, "min"], gain.loc[model, "max"]),
                      ratio_range(r["d5_min"], r["d5_max"]),
                      ratio_range(r["ratio_278kg_m5_min"], r["ratio_278kg_m5_max"]),
                      ratio_range(r["run6_m5_min"], r["run6_m5_max"])))
    out = ROOT / "paper" / "tables"
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(table, columns=["Model", "Output", "Form at a fixed pose", "In-range R²", "Strain gain γ",
                              "Damage gain d_{5}", "278 kg", "Run 6"]).to_csv(
        out / "table1.csv", index=False)


FIGURES = {"overview": overview, "force_ratio": force_ratio, "validation": validation, "extrapolation": extrapolation,
           "table1": table1}

if __name__ == "__main__":
    for name in sys.argv[1:] or FIGURES:
        FIGURES[name]()
