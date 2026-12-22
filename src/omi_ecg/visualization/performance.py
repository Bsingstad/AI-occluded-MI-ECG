"""Figures that describe model performance. Every function returns a matplotlib Figure."""

import numpy as np
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from sklearn.metrics import ConfusionMatrixDisplay, confusion_matrix

from omi_ecg.data.labels import CLASS_NAMES, N_CLASSES, OMI_CLASS, SUBGROUPS, diagnosis_mask
from omi_ecg.evaluation.metrics import predicted_omi

INK, MUTED, GRID = "#191919", "#666666", "#e3e3e3"
BACKBONE_COLORS = {"ecgfounder": "#257de0", "inceptiontime": "#f47230"}


def plot_confusion_matrix(classes, probabilities):
    if probabilities.shape[1] == N_CLASSES:
        truth, predicted, names = classes, probabilities.argmax(axis=1), CLASS_NAMES
    else:
        truth, predicted = classes == OMI_CLASS, predicted_omi(probabilities)
        names = ["Not OMI", "OMI"]
    matrix = confusion_matrix(truth, predicted, labels=range(len(names)))
    figure = Figure(figsize=(6, 5), layout="constrained")
    axes = figure.subplots()
    labels = [name.replace(" / ", " /\n") for name in names]
    ConfusionMatrixDisplay(matrix, display_labels=labels).plot(ax=axes, cmap="Blues", colorbar=False)
    axes.tick_params(axis="x", rotation=20)
    return figure


def plot_leaderboard(leaderboard, fold_aurocs):
    """OMI AUROC with 95% CI per experiment. With cross-validation, also one small dot per fold."""
    n_folds = leaderboard["folds"].max()
    figure = Figure(figsize=(9, 1.6 + 0.6 * len(leaderboard)), layout="constrained")
    axes = figure.subplots()
    for position, row in leaderboard[::-1].reset_index(drop=True).iterrows():
        color = BACKBONE_COLORS.get(row["backbone"], MUTED)
        axes.plot([row["ci_low"], row["ci_high"]], [position, position], color=color, lw=2, zorder=2)
        axes.plot(row["auroc"], position, "o", ms=10, color=color, mec="white", mew=2, zorder=4)
        values = fold_aurocs[row["experiment"]]
        if n_folds > 1:
            axes.plot(values, np.full(len(values), position - 0.22), "o", ms=4, color=MUTED, alpha=0.6, mew=0, zorder=3)
        axes.annotate(f"{row['auroc']:.3f}", (row["auroc"], position), xytext=(0, 9), textcoords="offset points",
                      ha="center", color=INK, fontsize=10)
    axes.set_yticks(range(len(leaderboard)), leaderboard["experiment"][::-1], color=INK)
    axes.set_ylim(-0.6, len(leaderboard) - 0.3)
    axes.set_xlabel(f"AUROC for OMI (mean of {n_folds} folds)" if n_folds > 1 else "AUROC for OMI", color=MUTED)
    axes.set_title("Cross-validated OMI detection" if n_folds > 1 else "OMI detection in the test set", loc="left",
                   color=INK)
    axes.grid(axis="x", color=GRID, lw=0.8)
    axes.set_axisbelow(True)
    axes.tick_params(length=0, labelcolor=INK)
    axes.spines[:].set_visible(False)
    handles = [Line2D([], [], marker="o", ls="-", lw=2, ms=8, color=BACKBONE_COLORS.get(name, MUTED),
                      label=f"{name}: AUROC and 95% CI") for name in sorted(set(leaderboard["backbone"]))]
    if n_folds > 1:
        handles.append(Line2D([], [], marker="o", ls="", ms=4, color=MUTED, alpha=0.6, label="single fold"))
    figure.legend(handles=handles, loc="outside lower center", ncols=len(handles), frameon=False)
    return figure


def plot_feature_map(embedding, classes, diagnosis=None):
    """2-D map (UMAP) of the model's features, coloured by class; OMI is split in STEMI and NSTEMI."""
    omi = classes == OMI_CLASS
    groups = [(CLASS_NAMES[0], "tab:blue", classes == 0), (CLASS_NAMES[1], "tab:orange", classes == 1)]
    if diagnosis is None:
        groups.append((CLASS_NAMES[2], "tab:red", omi))
    else:
        stemi = diagnosis_mask(diagnosis, SUBGROUPS["STEMI"])
        groups += [(f"{CLASS_NAMES[2]} - NSTEMI", "tab:red", omi & ~stemi),
                   (f"{CLASS_NAMES[2]} - STEMI", "tab:purple", omi & stemi)]
    figure = Figure(figsize=(8, 6), layout="constrained")
    axes = figure.subplots()
    for name, color, mask in groups:
        axes.scatter(*embedding[mask].T, color=color, label=name, alpha=0.6, s=10, linewidths=0)
    axes.set(title="UMAP of the test set features", xlabel="UMAP 1", ylabel="UMAP 2")
    axes.legend(markerscale=3, framealpha=0.7)
    return figure


def plot_detection_overlap(classes, detected_a, detected_b, diagnosis, name_a, name_b):
    """Number of OMI recordings found by model A only, both, B only, or neither, per subgroup."""
    omi = classes == OMI_CLASS
    stemi = diagnosis_mask(diagnosis, SUBGROUPS["STEMI"])
    groups = {"STEMI": omi & stemi, "NSTEMI": omi & ~stemi, "All OMI": omi}
    outcomes = [(f"{name_a} only", "#257de0", detected_a & ~detected_b), ("Both", "#6a4ce2", detected_a & detected_b),
                (f"{name_b} only", "#f47230", ~detected_a & detected_b),
                ("Neither", "#8a8a8a", ~detected_a & ~detected_b)]
    figure = Figure(figsize=(9, 3.4), layout="constrained")
    axes = figure.subplots()
    left = np.zeros(len(groups))
    for name, color, found in outcomes:
        counts = np.array([(mask & found).sum() for mask in groups.values()])
        shares = 100 * counts / [max(mask.sum(), 1) for mask in groups.values()]
        bars = axes.barh(range(len(groups)), shares, left=left, height=0.55, color=color, ec="white", lw=2, label=name)
        axes.bar_label(bars, [str(count) if share > 4 else "" for count, share in zip(counts, shares, strict=True)],
                       label_type="center", color="white", fontweight="bold")
        left += shares
    axes.set_yticks(range(len(groups)), [f"{name} (n={mask.sum()})" for name, mask in groups.items()])
    axes.invert_yaxis()
    axes.set(xlabel="Share of OMI recordings (%)", xlim=(0, 100))
    axes.spines[:].set_visible(False)
    axes.tick_params(length=0)
    figure.legend(loc="outside lower center", ncols=4, frameon=False)
    return figure
