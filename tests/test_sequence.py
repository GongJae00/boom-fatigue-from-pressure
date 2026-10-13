"""The sequence stage: its validation draw, its scorer and M0 counterpart, the output form of the statics head and
of the two controls, the encoder layer without LayerNorm, and the seeding of the networks' initial weights."""
import os
import subprocess
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
from torch import nn

from conftest import deviation_from_affine, untrained
from damage.miner import damage_table
from damage.ratio import ratio
from data.runs import RUN6
from sequence.models import MODELS
from sequence.networks import EncoderLayerWithoutNorm
from sequence.ratio import fold_row, m0_predictions, training_supply_runs
from sequence.scaling import deficit_explained, scaled, sweep_runs
from sequence.sensitivity import DIRECT, VARIANTS, shift_table, summary, verdict
from sequence.table import backbone_table, ranking
from sequence.train import FOLDS, SEEDS, VALIDATION_RUNS, fold_runs, training_runs
from strain.map import calibrate

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize("fold", FOLDS)
def test_validation_draw_is_stratified_and_keeps_small_payloads_in_training(study, fold):
    """Per seed: eight validation runs from the training pool, split over the payloads with at least three runs in the
    pool in proportion to their runs (within one run), none from a smaller payload (148 kg keeps both its runs in
    training); training and validation partition the pool."""
    pool, held, _ = fold_runs(study.payload, fold)
    counts = {P: int(np.sum(study.payload[pool] == P)) for P in set(study.payload[pool])}
    eligible = {P: n for P, n in counts.items() if n >= 3}
    for seed in SEEDS:
        training, validation = training_runs(study.payload, fold, seed)
        assert len(validation) == VALIDATION_RUNS
        assert sorted(training + validation) == sorted(pool)
        for P, n in counts.items():
            drawn = int(np.sum(study.payload[validation] == P))
            if P in eligible:
                assert abs(drawn - VALIDATION_RUNS * n / sum(eligible.values())) < 1
            else:
                assert drawn == 0


def test_m0_per_seed_is_fitted_on_the_training_runs_only(study, design):
    """M0's counterpart of each sequence model is fitted on that seed's training runs: changing the validation runs'
    strain leaves its prediction unchanged, and it differs from M0 fitted on the whole pool."""
    fold, seed = 278, 20
    training, validation = training_runs(study.payload, fold, seed)
    held = fold_runs(study.payload, fold)[1][:3]
    predicted = m0_predictions(study, design, fold, seed)
    disturbed = replace(design, sums=[dict(r, sy=2 * r["sy"], Szy=2 * r["Szy"]) if i in validation else r
                                      for i, r in enumerate(design.sums)])
    refit = calibrate(disturbed, training)
    whole_pool = calibrate(design, training + validation)
    for i in held:
        assert np.array_equal(predicted[i], refit(i))
        assert not np.allclose(predicted[i], whole_pool(i))


def test_scorer_on_held_out_m0(study, design, measured):
    """M0 of the 180 kg fold, fitted on the training runs of seed 20, scores as its row of results/sequence/ratio.csv:
    lift-boom R^2 0.901 and four-gauge damage ratio 0.901 (m = 3) and 0.927 (m = 5) at fc 5 Hz, 0.989 for run 6 alone. M0's prediction is computed from the data, so no stored prediction is needed. The tolerance
    holds with one BLAS thread, the condition under which the tests are run."""
    held = np.flatnonzero(study.payload == 180).tolist()
    run6 = next(i for i, r in enumerate(study.runs) if r.name.startswith(RUN6))
    predicted = m0_predictions(study, design, 180, 20)
    D_pred = np.full(measured.shape, np.nan)
    D_pred[held] = [damage_table(predicted[i]) for i in held]
    row = fold_row(study, measured, predicted, D_pred, held, run6, training_supply_runs(study, held, held))
    expected = dict(R2_lift=0.901146086481719, all_m3=0.9012045308084896, lift_m3=0.8984557227992697,
                    all_m5=0.9266852541286538, lift_m5=0.9259562085402903, run6_all_m5=0.9888279111506525,
                    all_m5_training_supply=0.9218566620705356)
    assert row["runs"] == 44
    assert np.allclose([row[k] for k in expected], list(expected.values()), rtol=0, atol=1e-12)


def test_sweep_runs_leave_out_run6_unless_asked(study):
    """The reported pressure-scaling sweep draws its twelve 180 kg runs without run 6; the set fixed before the sweep,
    on which the ranking threshold was set, draws from the same runs with run 6 allowed and contains it."""
    run6 = next(i for i, r in enumerate(study.runs) if r.name.startswith(RUN6))
    reported, with_run6 = sweep_runs(study), sweep_runs(study, with_run6=True)
    assert len(reported) == len(with_run6) == 12
    assert run6 not in reported and run6 in with_run6
    assert all(study.payload[i] == 180 for i in reported + with_run6)


def test_training_supply_runs_278kg(study, design, measured):
    """On the 278 kg fold, 18 of the 33 held-out runs are step runs at 90 bar, a supply pressure of the training step
    runs; the 13 step runs at 100-130 bar and the two trajectory runs are left out. M0 of seed 20 scores 1.002 over the
    18 (results/sequence/ratio.csv, all_m5_training_supply)."""
    held = np.flatnonzero(study.payload == 278).tolist()
    supply_runs = training_supply_runs(study, held, held)
    predicted = m0_predictions(study, design, 278, 20)
    D_pred = np.full(measured.shape, np.nan)
    D_pred[supply_runs] = [damage_table(predicted[i]) for i in supply_runs]
    assert len(supply_runs) == 18
    assert np.isclose(ratio(D_pred, measured, supply_runs, slice(None), 5, 5), 1.002041495491103, rtol=0, atol=1e-12)


def test_backbone_table_from_stored_scores():
    """The backbone table (Tables 2 and 3) from results/sequence/: of its rows only Chronos-2 with a direct output fails
    the in-range gate (M0's seed-median lift R^2 on the 95 and 180 kg folds, 0.917 and 0.893, minus 0.02); the LSTM
    head's 278 kg four-gauge m = 5 ratio spans 0.919-0.967 over seeds; M0's d5 is 1."""
    T = backbone_table().set_index("model")
    assert T.index[~T.in_range_gate].tolist() == ["chronos2"]
    assert np.allclose(T.loc["lstm_head", ["ratio_278kg_m5_min", "ratio_278kg_m5_max"]].astype(float),
                       [0.919, 0.967], rtol=0, atol=5e-4)
    assert T.loc["M0", "d5_mean"] == 1


# Parameter counts in the records of the reported fits (`parameters` of each MODEL_sSEED_PFOLD.npz).
REPORTED_SIZES = dict(transformer=112832, lstm=136708, mamba2=113188, lti_ssm=102436, relu_tcn=124228,
                      transformer_bounded_head=129504, lstm_head=138772, mamba2_bounded_head=114260,
                      lti_ssm_bounded_head=103508, relu_tcn_bounded_head=125300)


def size(model):
    return sum(p.numel() for p in model.parameters())


def test_default_width_keeps_the_reported_sizes():
    """Every model of the backbone table has, at the default width, the parameter count of its reported fits; each
    direct model's width-128 variant of sequence.sensitivity is larger."""
    assert {name: size(MODELS[name]()) for name in REPORTED_SIZES} == REPORTED_SIZES
    assert all(size(VARIANTS[f"{m}_width128"][2]()) > 2 * REPORTED_SIZES[m] for m in DIRECT)


def test_sensitivity_verdict():
    """under-predicts: every seed's m = 5 ratio below 0.85; recovers: every seed at m = 3 and 5 in [0.85, 1.15]."""
    assert verdict([0.90, 0.95, 0.88], [0.80, 0.84, 0.70]) == "under-predicts"
    assert verdict([0.90, 0.95, 0.88], [0.86, 1.15, 0.85]) == "recovers"
    assert verdict([0.80, 0.95, 0.88], [0.86, 1.10, 0.90]) == "partial"
    assert verdict([0.90, 0.95, 0.88], [0.86, 0.84, 0.90]) == "partial"


def test_sensitivity_table_from_stored_scores():
    """results/sequence/sensitivity_table.csv, recomputed from the 120 stored fits: every direct variant of the
    pre-registered settings passes the in-range gate and under-predicts the 278 kg damage (m = 5 at most 0.773), and so
    does the post hoc width 128 at 30,000 steps (at most 0.737); at 30,000 steps four heads recover and the ReLU TCN
    head is partial (one seed at m = 5 0.844)."""
    fits = pd.read_csv(ROOT / "results" / "sequence" / "sensitivity.csv")
    stored = pd.read_csv(ROOT / "results" / "sequence" / "sensitivity_table.csv")
    T = summary(fits, pd.read_csv(ROOT / "results" / "sequence" / "ratio.csv"))
    assert len(fits) == 120 and T.model.tolist() == stored.model.tolist() == list(VARIANTS)
    numbers = stored.select_dtypes("number").columns
    assert np.allclose(T[numbers].astype(float), stored[numbers], rtol=0, atol=1e-12, equal_nan=True)
    assert T.drop(columns=numbers).astype(str).equals(stored.drop(columns=numbers).astype(str))
    T = T.set_index("model")
    direct = T[T.reported.isin(DIRECT) & T.variant.isin(["steps30k", "width128"])]
    assert len(direct) == 10 and direct.in_range_gate.astype(bool).all()
    assert (direct.verdict == "under-predicts").all() and np.isclose(direct.ratio_278kg_m5_max.max(), 0.773, atol=5e-4)
    posthoc = T[T.variant == "width128_steps30k"]
    assert posthoc.reported.tolist() == DIRECT and posthoc.in_range_gate.isna().all()
    assert (posthoc.verdict == "under-predicts").all() and np.isclose(posthoc.ratio_278kg_m5_max.max(), 0.737, atol=5e-4)
    heads = T[~T.reported.isin(DIRECT)]
    assert heads.verdict.to_dict() == {f"{m}_steps30k": "partial" if m == "relu_tcn_bounded_head" else "recovers"
                                       for m in heads.reported}
    assert np.isclose(T.loc["relu_tcn_bounded_head_steps30k", "ratio_278kg_m5_min"], 0.844, atol=5e-4)


def test_sensitivity_shift_from_stored_scores():
    """results/sequence/sensitivity_shift.csv, from the stored fits against the reported models of the same seed on the
    278 kg fold at m = 5: width 128 raises the ratio in 14 of 15 seeds (mean +0.054), 30,000 steps barely moves it (mean
    +0.019), both at once (post hoc) by +0.069, and 30,000 steps lowers the heads by 0.048 on average."""
    T = shift_table(pd.read_csv(ROOT / "results" / "sequence" / "sensitivity.csv"),
                    pd.read_csv(ROOT / "results" / "sequence" / "ratio.csv"))
    stored = pd.read_csv(ROOT / "results" / "sequence" / "sensitivity_shift.csv")
    assert T.drop(columns="mean_shift").equals(stored.drop(columns="mean_shift"))
    assert np.allclose(T.mean_shift, stored.mean_shift, rtol=0, atol=1e-12)
    shift = T.set_index(["variant", "head"])
    assert shift.loc[("width128", False), ["seeds", "raised"]].tolist() == [15, 14]
    assert np.allclose(shift.loc[[("width128", False), ("steps30k", False), ("width128_steps30k", False),
                                  ("steps30k", True)], "mean_shift"], [0.054, 0.019, 0.069, -0.048], rtol=0, atol=5e-4)


def test_heads_match_or_beat_the_statics_model_strain_on_278kg():
    """On the 278 kg fold every seed of the five statics heads reaches at least the lift-boom strain R2 of the
    statics model fitted on the same training runs (0.894-0.941 against 0.890-0.895), while the direct outputs fall to
    0.026-0.843."""
    ratio = pd.read_csv(ROOT / "results" / "sequence" / "ratio.csv")
    heavy = ratio[ratio.fold == 278].set_index(["model", "seed"]).R2_lift
    heads = ["transformer_bounded_head", "lstm_head", "mamba2_bounded_head", "lti_ssm_bounded_head",
             "relu_tcn_bounded_head"]
    for head in heads:
        for seed in SEEDS:
            assert heavy[head, seed] >= heavy["M0", seed]
    assert np.allclose([heavy[heads].min(), heavy[heads].max(), heavy[DIRECT].min(), heavy[DIRECT].max()],
                       [0.894, 0.941, 0.026, 0.843], rtol=0, atol=5e-4)


def test_lstm_damage_gain_falls_below_its_mean_strain_gain():
    """If every sample grew by the LSTM's strain gain g(1.3) (0.758-0.824), its damage gain would be about
    ((1 + 0.3 g) / 1.3)^5 = 0.750-0.812; the stored d5(1.3) of every seed is lower (0.686-0.701), so its larger peaks
    grow less."""
    sweep = pd.read_csv(ROOT / "results" / "sequence" / "scaling.csv")
    lstm = sweep[(sweep.model == "lstm") & (sweep.s == 1.3)]
    uniform = ((1 + 0.3 * lstm.g) / 1.3) ** 5
    assert np.allclose([lstm.g.min(), lstm.g.max(), uniform.min(), uniform.max()], [0.758, 0.824, 0.750, 0.812],
                       rtol=0, atol=5e-4)
    assert (lstm.damage_gain_m5 < uniform).all()
    assert np.allclose([lstm.damage_gain_m5.min(), lstm.damage_gain_m5.max()], [0.686, 0.701], rtol=0, atol=5e-4)


def test_ranking_holds_only_on_the_m5_damage_of_all_278kg_runs():
    """results/sequence/ranking.csv, recomputed from the stored ratios and sweeps: d5(1.3) ranks the 278 kg m = 5 ratio
    over all runs (rho 0.864 over 15 models, 0.70 over five backbone medians), but not at m = 3 (0.389, -0.10) nor on the
    278 kg step runs at 90 bar (-0.064, -0.60), whose damage the two 100-bar runs do not dominate."""
    stored = pd.read_csv(ROOT / "results" / "sequence" / "ranking.csv")
    T = ranking()
    assert T.drop(columns="rho").equals(stored.drop(columns="rho"))
    assert np.allclose(T.rho, stored.rho, rtol=0, atol=1e-12)
    rho = T.set_index(["ratio", "models"]).rho
    expected = {("278 kg, m = 5", "direct, five backbones"): 0.864, ("278 kg, m = 5", "backbone medians"): 0.70,
                ("278 kg, m = 3", "direct, five backbones"): 0.389, ("278 kg, m = 3", "backbone medians"): -0.10,
                ("278 kg step runs at 90 bar, m = 5", "direct, five backbones"): -0.064,
                ("278 kg step runs at 90 bar, m = 5", "backbone medians"): -0.60}
    assert np.allclose([rho[k] for k in expected], list(expected.values()), rtol=0, atol=5e-4)


def test_deficit_share_covers_the_five_direct_backbones():
    """results/sequence/scaling_deficit.csv, recomputed from the stored sweeps and ratios, has one row for each direct
    backbone per sweep; the share of the 278 kg lift-boom m = 5 deficit that the sweep explains at s = 1.3 runs from
    0.597 (LSTM) to 0.774 (Mamba-2) on the reported sweep and from 0.339 to 0.713 on the first one."""
    stored = pd.read_csv(ROOT / "results" / "sequence" / "scaling_deficit.csv")
    shares = dict(transformer=0.598, lstm=0.597, mamba2=0.774, lti_ssm=0.632, relu_tcn=0.752)
    for sweep in ("reselected", "first, run 6 allowed"):
        T = deficit_explained(sweep)
        S = stored[stored.sweep == sweep]
        assert T.model.tolist() == S.model.tolist() == list(shares)
        assert np.allclose(S.drop(columns=["sweep", "model"]), T.drop(columns=["sweep", "model"]), rtol=0, atol=1e-12)
    assert np.allclose(deficit_explained().deficit_explained_m5, list(shares.values()), rtol=0, atol=5e-4)
    first = deficit_explained("first, run 6 allowed").deficit_explained_m5
    assert np.allclose([first.min(), first.max()], [0.339, 0.713], rtol=0, atol=5e-4)


@pytest.mark.parametrize("model_name", ["lstm_head", "transformer_bounded_head"])
def test_statics_head_is_affine_in_pressure_magnitude(model_name):
    """The head's gains and pose term read only the angles and p/|p|, so scaling the pressures leaves them unchanged
    and the output y = sum_i (p_i/s_i) g_i + h moves in proportion: y(1.6p) - y(p) = 2 (y(1.3p) - y(p))."""
    model, x = untrained(model_name)
    context = model.context_channels
    assert np.allclose(model.inputs(scaled(x, 1.7))[:, :context], model.inputs(x)[:, :context], rtol=0, atol=1e-12)
    assert deviation_from_affine(model_name) < 1e-5


@pytest.mark.parametrize("model_name", ["lstm_magnitude_head", "transformer_bounded_magnitude_head"])
def test_control_a_gains_depend_on_pressure_magnitude(model_name):
    """Control (A) adds the four chamber pressure magnitudes |p_i| to the gains' context, so its output is no longer
    affine in the pressure magnitude."""
    model, x = untrained(model_name)
    context = model.context_channels
    assert not np.allclose(model.inputs(scaled(x, 1.7))[:, :context], model.inputs(x)[:, :context])
    assert deviation_from_affine(model_name) > 0.01


@pytest.mark.parametrize("model_name", ["lstm_revin", "transformer_revin"])
def test_control_b_is_proportional_to_pressure(model_name):
    """Control (B) has no additive pose term: y(1.3p) = 1.3 y(p)."""
    model, x = untrained(model_name)
    y, y_scaled = model.strain(x), model.strain(scaled(x, 1.3))
    assert np.abs(y_scaled - 1.3 * y).max() / np.abs(y).max() < 1e-5


def test_layer_without_layernorm_is_the_encoder_layer_with_identity_norms():
    """In training, with the same dropout draws, the layer equals nn.TransformerEncoderLayer whose two LayerNorms are
    replaced by the identity (the definition the reported models were trained with)."""
    torch.manual_seed(0)
    layer = EncoderLayerWithoutNorm(64, 4, 128, dropout=0.1, batch_first=True, norm_first=True)
    reference = nn.TransformerEncoderLayer(64, 4, 128, dropout=0.1, batch_first=True, norm_first=True)
    reference.load_state_dict(layer.state_dict(), strict=False)
    reference.norm1, reference.norm2 = nn.Identity(), nn.Identity()
    x = torch.randn(8, 32, 64)
    torch.manual_seed(1)
    y = layer(x)
    torch.manual_seed(1)
    assert torch.equal(y, reference(x))


def test_transformer_without_layernorm_leaves_other_models_unchanged():
    """Its prediction without gradients (the fused-kernel condition of nn.MultiheadAttention) equals the one with
    gradients, and building and running it changes neither PyTorch's global attention setting nor the standard
    Transformer's prediction."""
    standard, x = untrained("transformer")
    before = standard.strain(x)
    model, _ = untrained("transformer_no_layernorm")
    with torch.no_grad():
        without_gradients = model(torch.tensor(model.inputs(x)[None, :512], dtype=torch.float32))
    with_gradients = model(torch.tensor(model.inputs(x)[None, :512], dtype=torch.float32)).detach()
    assert torch.equal(without_gradients, with_gradients)
    assert torch.backends.mha.get_fastpath_enabled()
    assert np.array_equal(standard.strain(x), before)


INITIAL_WEIGHTS = """
import hashlib, sys, torch
torch.manual_seed(int(sys.argv[1]))
from sequence.models import MODELS
for name in ("transformer", "lstm"):
    print(name, hashlib.sha256(b"".join(p.detach().numpy().tobytes() for p in MODELS[name]().parameters())).hexdigest())
"""


def initial_weights(seed):
    """Fingerprints of the Transformer's and the LSTM's initial weights, seeded in a fresh process before the stage is
    imported, as `sequence.train` seeds before it builds a model. Seeding at import would make every seed equal."""
    out = subprocess.run([sys.executable, "-c", INITIAL_WEIGHTS, str(seed)], capture_output=True, text=True,
                         check=True, cwd=ROOT, env={**os.environ, "PYTHONPATH": str(ROOT)}).stdout
    return dict(line.split() for line in out.splitlines())


def test_seed_sets_initial_weights():
    first, again, other = initial_weights(20), initial_weights(20), initial_weights(21)
    assert first == again
    assert all(first[name] != other[name] for name in ("transformer", "lstm"))
