"""The backbone table: each backbone with a direct output and with the statics head, the 278 kg payload held out. It
supplies the seed-median strain R^2 on the 95 and 180 kg folds in Table 2 and the in-range gate.

Read from results/sequence/ratio.csv and scaling.csv; each value column summarises seeds 20-22.
- In-range gate: the seed-median lift-boom strain R^2 (R2_lift) on the 95 kg and the 180 kg folds. A row passes when
  both reach M0's seed median on the same fold minus GATE_MARGIN; a row that fails is reported but not interpreted.
- 278 kg: the four-gauge damage ratio at fc 5 Hz, m = 3 and 5, of the 278 kg fold (mean, min, max), and whether
  every seed at both m lies in ALLOWANCE_BAND, the allowance band, fixed after the LSTM and Transformer heads' results
  and before the Mamba-2, LTI SSM and ReLU TCN heads were trained.
- Run 6: the four-gauge m = 5 ratio of run 6 alone, from the 180 kg fold (min, max).
- d5: the m = 5 damage gain of the pressure-scaling sweep at s = SCALE, the model's damage growth relative to M0's;
  SCALE lies above 1.24, the median same-pose lift force of 278 kg relative to 180 kg (strain/force_ratio.py). 1 for
  M0 by definition.
Run as `python -m sequence.table` after sequence.ratio and sequence.scaling; writes
results/sequence/table_backbones.csv.
"""
from pathlib import Path

import pandas as pd

RESULTS = Path(__file__).resolve().parents[1] / "results" / "sequence"
SCALE = 1.3
GATE_MARGIN = 0.02
ALLOWANCE_BAND = (0.85, 1.15)
TABLE_ROWS = {  # model: (backbone, output path)
    "M0": ("Statics model", "statics"),
    "transformer": ("Transformer", "direct"),
    "transformer_bounded_head": ("Transformer", "head"),
    "lstm": ("LSTM", "direct"),
    "lstm_head": ("LSTM", "head"),
    "mamba2": ("Mamba-2", "direct"),
    "mamba2_bounded_head": ("Mamba-2", "head"),
    "lti_ssm": ("LTI SSM", "direct"),
    "lti_ssm_bounded_head": ("LTI SSM", "head"),
    "relu_tcn": ("ReLU TCN", "direct"),
    "relu_tcn_bounded_head": ("ReLU TCN", "head"),
}


def backbone_table():
    ratio = pd.read_csv(RESULTS / "ratio.csv")
    sweep = pd.read_csv(RESULTS / "scaling.csv")
    gate = ratio[ratio.fold.isin([95, 180])].groupby(["model", "fold"]).R2_lift.median().unstack()
    threshold = gate.loc["M0"] - GATE_MARGIN
    heavy = ratio[ratio.fold == 278].groupby("model")[["all_m3", "all_m5"]].agg(["mean", "min", "max"])
    run6 = ratio[ratio.fold == 180].groupby("model").run6_all_m5.agg(["min", "max"])
    d5 = sweep[sweep.s == SCALE].groupby("model").damage_gain_m5.agg(["mean", "min", "max"])

    rows = []
    for model, (backbone, output) in TABLE_ROWS.items():
        row = dict(model=model, backbone=backbone, output=output, R2_lift_95=gate.loc[model, 95],
                   R2_lift_180=gate.loc[model, 180], in_range_gate=bool((gate.loc[model] >= threshold).all()))
        for m in (3, 5):
            for statistic in ("mean", "min", "max"):
                row[f"ratio_278kg_m{m}_{statistic}"] = heavy.loc[model, (f"all_m{m}", statistic)]
        row["recovers_278kg"] = all(ALLOWANCE_BAND[0] <= heavy.loc[model, (f"all_m{m}", "min")]
                                    and heavy.loc[model, (f"all_m{m}", "max")] <= ALLOWANCE_BAND[1] for m in (3, 5))
        row.update(run6_m5_min=run6.loc[model, "min"], run6_m5_max=run6.loc[model, "max"])
        row.update({f"d5_{statistic}": d5.loc[model, statistic] for statistic in ("mean", "min", "max")})
        rows.append(row)
    return pd.DataFrame(rows)


def main():
    T = backbone_table()
    T.to_csv(RESULTS / "table_backbones.csv", index=False)
    print(T.drop(columns="model").round(3).to_string(index=False))


if __name__ == "__main__":
    main()
