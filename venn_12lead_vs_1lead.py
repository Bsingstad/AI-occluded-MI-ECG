"""Venn diagrams of the OMI recordings detected by the 12-lead vs the 1-lead (lead II) CORAL model.

Reads the per-sample CSVs written by the two inference scripts (<stem>ordinal_results.csv), joins them
on jobID, and draws one two-set Venn per OMI subgroup (STEMI / NSTEMI). An OMI recording (true_label == 2)
counts as "detected" when the model predicts class 2 (pred_label == 2, i.e. argmax of the CORAL probabilities).

Usage:
    python venn_12lead_vs_1lead.py \
        --csv12 AI-occluded-MI-ECG/reports/test_results/final_dataset/<stem>ordinal_results.csv \
        --csv1  1_lead_results/test_results/<stem>ordinal_results.csv \
        --out   1_lead_results/figures/venn_12lead_vs_1lead.png
"""
import argparse
import os

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle

STEMI_COLUMN = "Indikasjon"
ID_COLUMN = "jobID"
OMI_CLASS = 2
C12, C1 = "tab:blue", "tab:orange"


def subgroup_masks(df):
    """Boolean masks (STEMI / NSTEMI incl. UAP) - same grouping as the training scripts."""
    col = df[STEMI_COLUMN]
    if col.dtype == bool or np.issubdtype(col.dtype, np.integer):
        stemi = col.astype(int).values == 1
        return {"STEMI": stemi, "NSTEMI": ~stemi}
    up = col.astype(str).str.upper()
    stemi = (up == "STEMI").values
    return {"STEMI": stemi, "NSTEMI": ~stemi}   # every non-STEMI OMI (NSTEMI, UAP, other) is NSTEMI-like


def draw_venn(ax, only12, both, only1, missed, title):
    r, d = 1.0, 1.0   # circle radius, centre distance
    ax.add_patch(Circle((-d / 2, 0), r, fc=C12, ec=C12, alpha=0.35, lw=2))
    ax.add_patch(Circle((+d / 2, 0), r, fc=C1,  ec=C1,  alpha=0.35, lw=2))
    ax.text(-d / 2 - 0.55, 0, str(only12), ha="center", va="center", fontsize=20, fontweight="bold")
    ax.text(0,             0, str(both),   ha="center", va="center", fontsize=20, fontweight="bold")
    ax.text(+d / 2 + 0.55, 0, str(only1),  ha="center", va="center", fontsize=20, fontweight="bold")
    ax.text(-d / 2 - 0.55, -0.32, "12-lead only", ha="center", fontsize=9)
    ax.text(0,             -0.32, "both",         ha="center", fontsize=9)
    ax.text(+d / 2 + 0.55, -0.32, "1-lead only",  ha="center", fontsize=9)
    ax.text(-d / 2, 1.18, "12-lead", ha="center", fontsize=12, color=C12, fontweight="bold")
    ax.text(+d / 2, 1.18, "1-lead (II)", ha="center", fontsize=12, color=C1, fontweight="bold")
    total = only12 + both + only1 + missed
    ax.text(0, -1.45, f"missed by both: {missed}   |   total OMI: {total}", ha="center", fontsize=10)
    ax.set_title(title, fontsize=13, pad=14)
    ax.set_xlim(-2.2, 2.2); ax.set_ylim(-1.7, 1.6)
    ax.set_aspect("equal"); ax.axis("off")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--csv12", required=True, help="results CSV of the 12-lead model")
    p.add_argument("--csv1",  required=True, help="results CSV of the 1-lead model")
    p.add_argument("--out",   default="venn_12lead_vs_1lead.png")
    args = p.parse_args()

    d12 = pd.read_csv(args.csv12)
    d1  = pd.read_csv(args.csv1)
    for name, d in (("12-lead", d12), ("1-lead", d1)):
        if d[ID_COLUMN].duplicated().any():
            raise SystemExit(f"{name} CSV has duplicated {ID_COLUMN} values; cannot join safely")

    m = d12[[ID_COLUMN, STEMI_COLUMN, "true_label", "pred_label"]].merge(
        d1[[ID_COLUMN, "true_label", "pred_label"]], on=ID_COLUMN, suffixes=("_12", "_1"))
    print(f"12-lead rows: {len(d12)}, 1-lead rows: {len(d1)}, matched on {ID_COLUMN}: {len(m)}")
    if (m["true_label_12"] != m["true_label_1"]).any():
        raise SystemExit("true_label differs between the two CSVs for the same jobID")

    omi = m["true_label_12"] == OMI_CLASS
    det12 = (m["pred_label_12"] == OMI_CLASS).values
    det1  = (m["pred_label_1"]  == OMI_CLASS).values
    groups = subgroup_masks(m)

    fig, axes = plt.subplots(1, 3, figsize=(15, 5.2))
    rows = []
    for ax, (name, gmask) in zip(axes, list(groups.items()) + [("All OMI", np.ones(len(m), bool))]):
        sel = omi.values & gmask
        a, b = det12[sel], det1[sel]
        only12, both, only1 = int((a & ~b).sum()), int((a & b).sum()), int((~a & b).sum())
        missed = int((~a & ~b).sum())
        draw_venn(ax, only12, both, only1, missed, f"OMI - {name} (n={sel.sum()})")
        rows.append({"group": name, "n_OMI": int(sel.sum()), "12lead_only": only12, "both": both,
                     "1lead_only": only1, "missed_by_both": missed,
                     "sens_12lead": (only12 + both) / max(sel.sum(), 1),
                     "sens_1lead": (only1 + both) / max(sel.sum(), 1)})
    fig.suptitle("OMI recordings detected: 12-lead vs 1-lead (lead II) model", fontsize=15)
    fig.tight_layout()

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    fig.savefig(args.out, dpi=200)
    tbl = pd.DataFrame(rows)
    print(tbl.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    tbl.to_csv(os.path.splitext(args.out)[0] + "_counts.csv", index=False)
    print(f"Saved {args.out}")


if __name__ == "__main__":
    main()
