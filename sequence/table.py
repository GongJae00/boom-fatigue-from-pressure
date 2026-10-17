"""The backbone table: the statics model and each backbone with a direct output and with the statics head, summarised
over seeds 20-22 from results/sequence/ratio.csv and scaling.csv.

- In-range gate: the seed-median lift-boom strain R^2 on the 95 and the 180 kg folds against the statics model's
  (sequence.score.GATE_MARGIN).
- 278 kg: the four-gauge damage ratio at fc 5 Hz, m = 3 and 5 (mean, min, max), and whether every seed at both m lies
  in the allowance band (sequence.score.ALLOWANCE_BAND).
- Run 6: the four-gauge m = 5 ratio of run 6 alone, from the 180 kg fold (min, max).
- d5: the m = 5 damage gain of the pressure-scaling sweep at s = SCALE (sequence.scaling), 1 for the statics model by
  definition.

Run after sequence.score and sequence.scaling.
"""
from pathlib import Path

import pandas as pd

from sequence.scaling import SCALE
from sequence.score import ALLOWANCE_BAND, GATE_MARGIN

RESULTS = Path(__file__).resolve().parents[1] / "results" / "sequence"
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
