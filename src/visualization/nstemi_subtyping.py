<<<<<<< Updated upstream
"""Subtype the OMI (true class 2) NSTEMIs and, separately, the OMI STEMIs of a test set from
their median-beat morphology (run_nstemi_subtyping is called once per group).

Pipeline (called from coral_ordinal_inference_3class.py after the model is evaluated):

1. select the class-2 (OMI) test recordings of the group: NSTEMI (and, as elsewhere in this repo, UAP)
   or STEMI;
2. get a median beat per recording: either precomputed (make_median_beats.py -> *_median.npy,
   heart-rate-normalised NeuroKit2 beats; no fiducials, so no biomarker table) or extracted here
   with NeuroKit2 (src/data/ecg/median_beats.py; adds fiducials and the biomarker table);
3. k-means on the median beats -- each beat is downsampled to 100 Hz, scaled by its overall RMS
   (so voltage does not drive the clusters), z-scored per sample point and reduced with PCA
   (90% of variance); k is chosen by silhouette unless given, and the chosen k is checked for
   stability with bootstrap re-clustering (adjusted Rand index);
4. UMAP of the model's latent space (test-set embedding) with each recording of the group drawn as a ring
   (green = correctly classified, red = misclassified) around a dot coloured by its k-means
   cluster, over all other test recordings in grey;
5. mean median beat per cluster against the mean of all the other clusters (one vs rest);
6. within each cluster, mean median beat binned by the model's predicted P(class 2), to see whether
   the beat morphology "evolves" with the OMI score inside a single, morphologically similar cluster
   (pooling the whole group washes this out -- see plot_probability_evolution);
7. biomarker table: waveform features (incl. QRS "slurring" measures) for each cluster vs rest,
   Mann-Whitney U / AUROC / Cohen's d with Benjamini-Hochberg FDR, and per-cluster accuracy
   (Wilson CI) with a permutation test for accuracy differing between clusters.

Caveats: k-means always returns k groups, so look at the silhouette / stability that are printed
before reading anything into the clusters; with few NSTEMIs per cluster the bands are wide.
The clusters can also reflect age, sex, bundle-branch block or heart rate rather than an
ischaemic subtype -- the summary table reports heart rate and QRS duration per cluster.
The p / FDR values in the cluster-vs-rest feature table are DESCRIPTIVE only: the clusters were
formed from the same beats, so features that describe the shapes will differ by construction.
Use AUROC / Cohen's d to see what defines a cluster, and confirm candidate biomarkers in
independent data (e.g. the training set) before claiming a subtype.
T-wave end is the least reliable fiducial (t_area / t_peak_amp are approximate).
"""

import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from scipy.stats import mannwhitneyu
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import adjusted_rand_score, silhouette_score
from sklearn.preprocessing import StandardScaler

from src.data.ecg.median_beats import (FEATURE_NAMES, LEADS, NOVEL, PRE, WIN, extract_median_beats,
                                       feature_frame)

LAYOUT = [[0, 3, 6, 9], [1, 4, 7, 10], [2, 5, 8, 11]]      # 3 x 4 clinical lead layout
NSTEMI_LABELS = ["NSTEMI", "UAP"]                            # same grouping as evaluate() in the script
# predicted-probability bins used by plot_probability_evolution / probability_bin_counts: narrower at
# the extremes (0.0-0.1, 0.9-1.0), wider in between
PROB_BIN_EDGES = [0.0, 0.1, 0.3, 0.5, 0.7, 0.9, 1.0]
# cluster colours avoid red / green, which are reserved for the correct / misclassified rings
CLUSTER_COLORS = ["#2a78d6", "#eda100", "#4a3aa7", "#e87ba4", "#52514e", "#86b6ef"]
GOOD, BAD = "#0ca30c", "#d03b3b"
INK, INK2, MUTED, GRID, GREY = "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7"
FONT = {"font.size": 12, "axes.titlesize": 13, "axes.labelsize": 12, "legend.fontsize": 11}
DEMOGRAPHICS = ["age", "Age", "Alder", "sex", "Sex", "Kjonn", "Kjønn"]


def group_mask(df, y_true, group="NSTEMI", stemi_column="Indikasjon"):
    """Boolean mask of test rows that are OMI (true class 2) AND of the given group ("NSTEMI" or
    "STEMI"), using the same conventions as evaluate() in the script."""
    if group not in ("NSTEMI", "STEMI"):
        raise ValueError(f"group must be 'NSTEMI' or 'STEMI', got {group!r}")
    is_omi = np.asarray(y_true) == 2
    col = df[stemi_column].reset_index(drop=True)
    if col.dtype == bool or np.issubdtype(col.dtype, np.integer):
        return (col.values.astype(int) == (1 if group == "STEMI" else 0)) & is_omi   # 1 = STEMI
    up = col.astype(str).str.upper()
    return (up.isin(NSTEMI_LABELS) if group == "NSTEMI" else (up == "STEMI")).values & is_omi


# ---------------------------------------------------------------------------
# Clustering
# ---------------------------------------------------------------------------

def cluster_representation(beats):
    """(n, 12, WIN) median beats -> PCA scores used by k-means."""
    x = beats[:, :, ::max(beats.shape[2] // 80, 1)]                    # ~80 points (100 Hz for WIN beats)
    x = x /(np.sqrt((x ** 2).mean(axis=(1, 2), keepdims=True)) + 1e-9)
    x = StandardScaler().fit_transform(x.reshape(len(x), -1))
    pca = PCA(n_components=min(30, len(x) - 1, x.shape[1]), random_state=0).fit(x)
    n_comp = int(np.searchsorted(np.cumsum(pca.explained_variance_ratio_), 0.90) + 1)
    return pca.transform(x)[:, :n_comp]


def choose_k(z, k=0, seed=42):
    """Silhouette scan over k = 2..6 (bounded by n); returns chosen k, its labels, and the scan table."""
    kmax = max(2, min(6, len(z) // 8))
    scan = []
    for kk in range(2, kmax + 1):
        km = KMeans(n_clusters=kk, n_init=50, random_state=seed).fit(z)
        scan.append(dict(k=kk, silhouette=silhouette_score(z, km.labels_), inertia=km.inertia_))
    scan = pd.DataFrame(scan)
    chosen = int(k) if k else int(scan.loc[scan["silhouette"].idxmax(), "k"])
    labels = KMeans(n_clusters=chosen, n_init=50, random_state=seed).fit(z).labels_
    return chosen, labels, scan


def stability(z, labels, k, n_boot=100, seed=42):
    """Mean / SD adjusted Rand index between the full clustering and bootstrap re-clusterings."""
    rng = np.random.default_rng(seed)
    aris = []
    for _ in range(n_boot):
        idx = rng.integers(0, len(z), len(z))
        km = KMeans(n_clusters=k, n_init=10, random_state=int(rng.integers(1 << 30))).fit(z[idx])
        aris.append(adjusted_rand_score(labels, km.predict(z)))
    return float(np.mean(aris)), float(np.std(aris))


# ---------------------------------------------------------------------------
# Statistics helpers
# ---------------------------------------------------------------------------

def wilson_ci(k, n, z=1.96):
    if n == 0:
        return np.nan, np.nan
    p = k / n
    denom = 1 + z ** 2 / n
    centre = (p + z ** 2 / (2 * n)) / denom
    half = z * np.sqrt(p * (1 - p) / n + z ** 2 / (4 * n ** 2)) / denom
    return centre - half, centre + half


def bh_fdr(p):
    p = np.asarray(p, float)
    out = np.full_like(p, np.nan)
    ok = np.isfinite(p)
    order = np.argsort(p[ok])
    q = p[ok][order] * ok.sum() / (np.arange(ok.sum()) + 1)
    q = np.minimum.accumulate(q[::-1])[::-1]
    tmp = np.empty(ok.sum())
    tmp[order] = np.clip(q, 0, 1)
    out[ok] = tmp
    return out


def accuracy_heterogeneity_p(clusters, correct, n_perm=5000, seed=42):
    """Permutation p-value for the chi-square statistic of (cluster x correct/incorrect)."""
    rng = np.random.default_rng(seed)
    correct = np.asarray(correct, bool)

    def stat(cor):
        p_all, s = cor.mean(), 0.0
        for c in np.unique(clusters):
            m = clusters == c
            for obs, exp in ((cor[m].sum(), p_all * m.sum()), ((~cor[m]).sum(), (1 - p_all) * m.sum())):
                if exp > 0:
                    s += (obs - exp) ** 2 / exp
        return s

    if correct.all() or (~correct).all():
        return 1.0
    obs = stat(correct)
    perm = np.array([stat(rng.permutation(correct)) for _ in range(n_perm)])
    return float((1 + (perm >= obs).sum()) / (n_perm + 1))


def cluster_feature_table(feats, clusters):
    """One-vs-rest comparison of every waveform feature for every cluster."""
    rows = []
    for c in np.unique(clusters):
        inside = clusters == c
        block = []
        for name in FEATURE_NAMES:
            v = feats[name].to_numpy()
            a, b = v[inside & np.isfinite(v)], v[~inside & np.isfinite(v)]
            if len(a) < 3 or len(b) < 3 or (np.ptp(np.r_[a, b]) == 0):
                continue
            u, p = mannwhitneyu(a, b, alternative="two-sided")
            pooled = np.sqrt(((len(a) - 1) * a.var(ddof=1) + (len(b) - 1) * b.var(ddof=1)) / (len(a) + len(b) - 2))
            feat, lead = name.split("|")
            block.append(dict(cluster=c + 1, feature=feat, lead=lead, novel=feat in NOVEL, n_in=len(a), n_out=len(b),
                              mean_in=a.mean(), mean_out=b.mean(), auroc=u / (len(a) * len(b)),
                              cohen_d=(a.mean() - b.mean()) / pooled if pooled > 0 else np.nan, p=p))
        block = pd.DataFrame(block)
        if len(block):
            block["fdr"] = bh_fdr(block["p"].to_numpy())
            rows.append(block)
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()


# ---------------------------------------------------------------------------
# Plots
# ---------------------------------------------------------------------------

def _style(ax):
    ax.set_facecolor("#fcfcfb")
    ax.grid(True, color=GRID, lw=0.6)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GREY)
    ax.tick_params(colors=MUTED)


def plot_umap_rings(embedding, is_nstemi, clusters, correct, path, title):
    """embedding: (N_test, 2). is_nstemi: mask over the test set (True where `clusters` / `correct` apply)."""
    with plt.rc_context(FONT):
        fig, ax = plt.subplots(figsize=(10, 8))
        fig.patch.set_facecolor("#fcfcfb")
        _style(ax)
        rest = ~is_nstemi
        ax.scatter(embedding[rest, 0], embedding[rest, 1], s=8, color=GREY, alpha=0.35, linewidths=0, zorder=1)
        pts = embedding[is_nstemi]
        ax.scatter(pts[:, 0], pts[:, 1], s=210, c=[GOOD if c else BAD for c in correct], linewidths=0, zorder=3)
        ax.scatter(pts[:, 0], pts[:, 1], s=85, c=[CLUSTER_COLORS[c % len(CLUSTER_COLORS)] for c in clusters],
                   edgecolors="#fcfcfb", linewidths=0.8, zorder=4)
        handles = [Line2D([], [], marker="o", ls="", markersize=9, markerfacecolor=CLUSTER_COLORS[c % 6],
                          markeredgecolor="none", label=f"cluster {c + 1} (n={(clusters == c).sum()})")
                   for c in np.unique(clusters)]
        handles += [Line2D([], [], marker="o", ls="", markersize=12, markerfacecolor="none", markeredgecolor=GOOD,
                           markeredgewidth=3, label=f"correct (n={int(correct.sum())})"),
                    Line2D([], [], marker="o", ls="", markersize=12, markerfacecolor="none", markeredgecolor=BAD,
                           markeredgewidth=3, label=f"misclassified (n={int((~correct).sum())})"),
                    Line2D([], [], marker="o", ls="", markersize=5, markerfacecolor=GREY, markeredgecolor="none",
                           label="other test recordings")]
        ax.legend(handles=handles, loc="best", frameon=True, framealpha=0.85)
        ax.set_xlabel("UMAP 1"); ax.set_ylabel("UMAP 2"); ax.set_title(title)
        fig.tight_layout()
        fig.savefig(path, dpi=150)
        plt.close(fig)


def _time_axis(n_samples, fs):
    """x values and label for a median beat: ms from the R-peak for the WIN-sample beats of
    extract_median_beats, otherwise % of the (heart-rate normalised) NeuroKit2 beat."""
    if n_samples == WIN:
        return (np.arange(WIN) - PRE) * 1000 / fs, "ms from R-peak anchor"
    return np.linspace(0, 100, n_samples), "% of beat (window normalised to heart rate)"


def _lead_grid(title, ylabel, xlabel):
    fig, axes = plt.subplots(3, 4, figsize=(17, 9), sharex=True)
    fig.patch.set_facecolor("#fcfcfb")
    for r in range(3):
        for c in range(4):
            ax = axes[r, c]
            _style(ax)
            ax.set_title(LEADS[LAYOUT[r][c]], loc="left", fontsize=12, color=INK)
            if c == 0:
                ax.set_ylabel(ylabel, fontsize=10, color=INK2)
            if r == 2:
                ax.set_xlabel(xlabel, fontsize=10, color=INK2)
    fig.suptitle(title, fontsize=14, color=INK)
    return fig, axes


def plot_cluster_vs_rest(beats, clusters, path, cluster, fs, group="NSTEMI"):
    t, xlabel = _time_axis(beats.shape[2], fs)
    inside = clusters == cluster
    fig, axes = _lead_grid(f"OMI-{group} subtype: cluster {cluster + 1} vs all other clusters (mean median beat)",
                           "amplitude (a.u.)", xlabel)
    for r in range(3):
        for c in range(4):
            lead = LAYOUT[r][c]
            for mask, color, ls, lw, name in ((~inside, INK2, "--", 1.3, "other clusters"),
                                              (inside, CLUSTER_COLORS[cluster % 6], "-", 1.8, f"cluster {cluster + 1}")):
                x = beats[mask, lead]
                mean = np.nanmean(x, 0)
                se = np.sqrt(np.nanvar(x, 0, ddof=1) / len(x)) if len(x) > 1 else np.zeros_like(mean)
                axes[r, c].plot(t, mean, color=color, ls=ls, lw=lw, label=f"{name} (n={mask.sum()})")
                axes[r, c].fill_between(t, mean - 1.96 * se, mean + 1.96 * se, color=color, alpha=0.14, lw=0)
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=2, frameon=False, fontsize=11, labelcolor=INK2)
    fig.tight_layout(rect=[0, 0.04, 1, 0.97])
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_detected_vs_missed(beats, detected, path, fs, group="NSTEMI"):
    """Joint mean median beat (shaded 95% CI over recordings) of the OMI recordings of `group` that the
    model detected (predicted class 2) vs those it missed. beats: (n, 12, T); detected: (n,) bool."""
    t, xlabel = _time_axis(beats.shape[2], fs)
    detected = np.asarray(detected, bool)
    fig, axes = _lead_grid(f"OMI-{group}: detected vs missed by the model (mean median beat, 95% CI)",
                           "amplitude (a.u.)", xlabel)
    for r in range(3):
        for c in range(4):
            for mask, color, name in ((detected, GOOD, "detected"), (~detected, BAD, "missed")):
                x = beats[mask, LAYOUT[r][c]]
                mean = np.nanmean(x, 0)
                se = np.sqrt(np.nanvar(x, 0, ddof=1) / len(x)) if len(x) > 1 else np.zeros_like(mean)
                axes[r, c].plot(t, mean, color=color, lw=1.8, label=f"{name} (n={mask.sum()})")
                axes[r, c].fill_between(t, mean - 1.96 * se, mean + 1.96 * se, color=color, alpha=0.18, lw=0)
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=2, frameon=False, fontsize=11, labelcolor=INK2)
    fig.tight_layout(rect=[0, 0.04, 1, 0.97])
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_controls_vs_missed(series, path, fs):
    """series: list of (name, color, beats (n, 12, T)). Mean median beat per lead with a shaded 95% CI."""
    t, xlabel = _time_axis(series[0][2].shape[2], fs)
    fig, axes = _lead_grid("Controls vs OMI missed by the model (mean median beat, 95% CI)",
                           "amplitude (a.u.)", xlabel)
    for r in range(3):
        for c in range(4):
            for name, color, b in series:
                x = b[:, LAYOUT[r][c]]
                mean = np.nanmean(x, 0)
                se = np.sqrt(np.nanvar(x, 0, ddof=1) / len(x)) if len(x) > 1 else np.zeros_like(mean)
                axes[r, c].plot(t, mean, color=color, lw=1.8, label=f"{name} (n={len(b)})")
                axes[r, c].fill_between(t, mean - 1.96 * se, mean + 1.96 * se, color=color, alpha=0.16, lw=0)
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=len(h), frameon=False, fontsize=11, labelcolor=INK2)
    fig.tight_layout(rect=[0, 0.04, 1, 0.97])
    fig.savefig(path, dpi=150)
    plt.close(fig)


def run_controls_vs_missed(df, y_true, y_pred, median_beats, out_dir, stemi_column="Indikasjon", fs=500, min_n=2):
    """Compare the median beat of healthy controls (true class 0) with the OMI-STEMI and OMI-NSTEMI
    recordings the model missed (true class 2, predicted class 0 or 1). median_beats: (N, 12, T') for
    all rows of df, NaN where extraction failed. Returns a dict of output paths."""
    os.makedirs(out_dir, exist_ok=True)
    df = df.reset_index(drop=True)
    y_true, y_pred = np.asarray(y_true).astype(int), np.asarray(y_pred).astype(int)
    if len(median_beats) != len(df):
        print(f"\nControls-vs-missed plot skipped: {len(median_beats)} median beats vs {len(df)} test rows")
        return {}
    usable = ~np.isnan(median_beats).any(axis=(1, 2))
    missed = (y_true == 2) & (y_pred != 2)

    masks = [("Controls", INK2, y_true == 0)]
    if stemi_column in df.columns:
        masks += [("Missed OMI-STEMI", BAD, missed & group_mask(df, y_true, "STEMI", stemi_column)),
                  ("Missed OMI-NSTEMI", CLUSTER_COLORS[1], missed & group_mask(df, y_true, "NSTEMI", stemi_column))]
    else:
        masks += [("Missed OMI", BAD, missed)]

    print(f"\n{'=' * 60}\nCONTROLS vs MISSED OMI")
    series = []
    for name, color, m in masks:
        n = int((m & usable).sum())
        print(f"  {name}: {n} usable median beats ({int(m.sum())} recordings)")
        if n >= min_n:
            series.append((name, color, median_beats[m & usable]))
    if len(series) < 2 or series[0][0] != "Controls":
        print("  plot skipped: need controls and at least one missed group with >= 2 usable beats")
        return {}

    path = os.path.join(out_dir, "controls_vs_missed_omi_mean_beat.png")
    plot_controls_vs_missed(series, path, fs)
    print(f"  saved {path}")
    return {"controls_vs_missed": path}


def plot_probability_evolution(beats, probs, path, fs, group="STEMI", edges=PROB_BIN_EDGES):
    """beats: (n, 12, T) median beats; probs: (n,) predicted P(class 2). One line per predicted-
    probability bin (PROB_BIN_EDGES by default: 0.0-0.1 in grey, 0.1-0.3 .. 0.9-1.0 in darkening red)
    showing the mean beat (no CI) in every lead, to show how the beat "evolves" with the OMI score."""
    edges = np.asarray(edges, dtype=float)
    cmap = plt.get_cmap("Reds")
    n_red = len(edges) - 2                                                # bins after the grey 0.0-0.1 one
    bins = []
    for i in range(len(edges) - 1):
        lo, hi = edges[i], edges[i + 1]
        m = (probs >= lo) & ((probs < hi) if hi < 1.0 else (probs <= hi))
        if m.sum() == 0:
            continue
        color = GREY if i == 0 else cmap(0.3 + 0.7 * (i - 1) / max(n_red - 1, 1))   # i=1 lightest, last darkest
        bins.append((lo, hi, color, m))

    t, xlabel = _time_axis(beats.shape[2], fs)
    fig, axes = _lead_grid(f"OMI-{group}: median beat by predicted OMI probability (class-2 score)",
                           "amplitude (a.u.)", xlabel)
    for r in range(3):
        for c in range(4):
            lead = LAYOUT[r][c]
            for lo, hi, color, m in bins:
                axes[r, c].plot(t, np.nanmean(beats[m, lead], 0), color=color, lw=1.6,
                                label=f"{lo:.1f}-{hi:.1f} (n={int(m.sum())})")
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=5, frameon=False, fontsize=9, labelcolor=INK2)
    fig.tight_layout(rect=[0, 0.07, 1, 0.97])
    fig.savefig(path, dpi=150)
    plt.close(fig)


def probability_bin_counts(probs, edges=PROB_BIN_EDGES):
    """probs: (n,) predicted P(class 2). Count of recordings in each bin of `edges` (PROB_BIN_EDGES
    by default)."""
    edges = np.asarray(edges, dtype=float)
    return [int(((probs >= edges[i]) & ((probs < edges[i + 1]) if edges[i + 1] < 1.0
                                        else (probs <= edges[i + 1]))).sum())
            for i in range(len(edges) - 1)]


def run_probability_evolution(df, y_true, probs, median_beats, out_dir, stemi_column="Indikasjon",
                              fs=500, min_n=3):
    """Plot the OMI-STEMI and, separately, OMI-NSTEMI median beat binned by the model's predicted
    P(class 2) (see plot_probability_evolution). Both groups are restricted to true class-2 (OMI)
    recordings, as in group_mask. probs: (N,) predicted P(class 2) for every row of df; median_beats:
    (N, 12, T') aligned to df (e.g. from load_median_beats), NaN where extraction failed.
    Returns a dict of output paths."""
    os.makedirs(out_dir, exist_ok=True)
    df = df.reset_index(drop=True)
    y_true, probs = np.asarray(y_true).astype(int), np.asarray(probs, dtype=float)
    if stemi_column not in df.columns:
        print(f"\nOMI probability-evolution plot skipped: column '{stemi_column}' not found in the test labels")
        return {}
    if len(median_beats) != len(df):
        print(f"\nOMI probability-evolution plot skipped: {len(median_beats)} median beats but "
              f"the test set has {len(df)} rows")
        return {}
    usable = ~np.isnan(median_beats).any(axis=(1, 2))

    print(f"\n{'=' * 60}\nOMI PROBABILITY EVOLUTION (median beat by predicted class-2 score)")
    paths = {}
    for group in ("STEMI", "NSTEMI"):
        m = group_mask(df, y_true, group, stemi_column) & usable
        counts = probability_bin_counts(probs[m])
        print(f"  OMI-{group}: {int(m.sum())} usable recordings; per-bin n ({PROB_BIN_EDGES}) = {counts}")
        if sum(1 for n in counts if n >= min_n) < 2:
            print(f"    fewer than 2 bins with >= {min_n} recordings -- skipping")
            continue
        tag = group.lower()
        path = os.path.join(out_dir, f"{tag}_probability_bins_mean_beat.png")
        plot_probability_evolution(median_beats[m], probs[m], path, fs, group)
        paths[f"probability_bins_{tag}"] = path
        print(f"    saved {path}")
    return paths


def plot_cluster_overview(beats, clusters, path, fs, group="NSTEMI"):
    t, xlabel = _time_axis(beats.shape[2], fs)
    fig, axes = _lead_grid(f"OMI-{group} subtypes: mean median beat per cluster (95% CI)", "amplitude (a.u.)", xlabel)
    for r in range(3):
        for c in range(4):
            for k in np.unique(clusters):
                x = beats[clusters == k, LAYOUT[r][c]]
                mean = np.nanmean(x, 0)
                se = np.sqrt(np.nanvar(x, 0, ddof=1) / len(x)) if len(x) > 1 else np.zeros_like(mean)
                axes[r, c].plot(t, mean, color=CLUSTER_COLORS[k % 6], lw=1.6,
                                label=f"cluster {k + 1} (n={(clusters == k).sum()})")
                axes[r, c].fill_between(t, mean - 1.96 * se, mean + 1.96 * se, color=CLUSTER_COLORS[k % 6],
                                        alpha=0.14, lw=0)
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=len(h), frameon=False, fontsize=11, labelcolor=INK2)
    fig.tight_layout(rect=[0, 0.04, 1, 0.97])
    fig.savefig(path, dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Orchestration
# ---------------------------------------------------------------------------

def load_median_beats(path):
    """Load a *_median.npy written by make_median_beats.py ((N, 250, 12)) as (N, 12, 250)."""
    return np.load(path).transpose(0, 2, 1)


def run_nstemi_subtyping(X_raw, df, y_true, y_pred, embedding, out_dir, stemi_column="Indikasjon",
                         class_names=None, k=0, fs=500, seed=42, min_n=20, median_beats=None, group="NSTEMI",
                         probs=None, min_n_prob_bin=2):
    """Cluster the OMI (true class 2) recordings of one group, `group` = "NSTEMI" (incl. UAP) or "STEMI".

    X_raw: (N, T, 12) unscaled test ECGs; df: test label DataFrame (same row order);
    y_true / y_pred: (N,) integer classes; embedding: (N, 2) UMAP of the test-set latent space.
    median_beats: optional precomputed (N, 12, T') median beats for ALL rows of df (NaN where
    extraction failed, e.g. from load_median_beats). When given, X_raw is not used (may be None) and
    the fiducial-based outputs (heart rate / QRS duration in the summary, biomarker table) are
    skipped, because the heart-rate-normalised beats carry no millisecond scale.
    probs: optional (N,) predicted P(class 2) for every row of df. When given, each cluster also gets
    its own median-beat-by-predicted-probability plot (see plot_probability_evolution), since pooling
    a whole group can average away trends that only show up within a morphologically similar cluster.
    Returns a dict of output paths (empty if there were too few usable recordings)."""
    os.makedirs(out_dir, exist_ok=True)
    tag = group.lower()                                                  # output filename prefix
    df = df.reset_index(drop=True)
    y_true, y_pred = np.asarray(y_true).astype(int), np.asarray(y_pred).astype(int)
    class_names = class_names or [str(c) for c in range(int(max(y_true.max(), y_pred.max())) + 1)]

    if stemi_column not in df.columns:
        print(f"\n{group} subtyping skipped: column '{stemi_column}' not found in the test labels")
        return {}
    in_group = group_mask(df, y_true, group, stemi_column)
    print(f"\n{'=' * 60}\nOMI-{group} SUBTYPING: {in_group.sum()} class-2 {group} recordings in the test set")
    if in_group.sum() < min_n:
        print(f"  fewer than {min_n} -- skipping (clustering would not be meaningful)")
        return {}

    idx = np.where(in_group)[0]
    if median_beats is not None:
        if len(median_beats) != len(df):
            print(f"  median beats have {len(median_beats)} rows but the test set has {len(df)} -- skipping")
            return {}
        beats, meta = np.asarray(median_beats[idx], dtype=np.float32), None
        usable = ~np.isnan(beats).any(axis=(1, 2))
        print(f"  precomputed median beat available for {usable.sum()}/{len(idx)}")
    else:
        beats, meta = extract_median_beats(X_raw[idx], fs=fs)
        usable = meta["ok"].to_numpy()
        print(f"  median beat extracted for {usable.sum()}/{len(idx)}; fiducials plausible for "
              f"{int(meta['fiducials_ok'].sum())}")
    if usable.sum() < min_n:
        print("  too few usable beats -- skipping")
        return {}

    idx, beats = idx[usable], beats[usable]
    meta = meta[usable].reset_index(drop=True) if meta is not None else None
    sub_mask = np.zeros(len(df), dtype=bool)
    sub_mask[idx] = True
    correct = y_true[idx] == y_pred[idx]

    paths = {}
    if correct.sum() >= 2 and (~correct).sum() >= 2:
        paths["detected_vs_missed"] = os.path.join(out_dir, f"{tag}_detected_vs_missed_mean_beat.png")
        plot_detected_vs_missed(beats, correct, paths["detected_vs_missed"], fs, group)
    else:
        print(f"  detected-vs-missed plot skipped: {int(correct.sum())} detected / {int((~correct).sum())} missed "
              f"(need at least 2 of each)")

    z = cluster_representation(beats)
    chosen_k, labels, scan = choose_k(z, k=k, seed=seed)
    print("  k-means scan on PCA(90% var) of the median beats:")
    print(scan.round(3).to_string(index=False))
    order = np.argsort(-np.bincount(labels))                            # cluster 1 = largest
    labels = np.argsort(order)[labels]
    ari_mean, ari_sd = stability(z, labels, chosen_k, seed=seed)
    sil = float(scan.loc[scan["k"] == chosen_k, "silhouette"].iloc[0]) if chosen_k in scan["k"].values else np.nan
    print(f"  chosen k={chosen_k}: silhouette={sil:.3f}, bootstrap stability ARI={ari_mean:.2f} +- {ari_sd:.2f} "
          f"(silhouette < ~0.15 or ARI < ~0.6 means weak structure: treat as a continuum, not subtypes)")

    paths["umap"] = os.path.join(out_dir, f"{tag}_umap_clusters_correctness.png")
    plot_umap_rings(np.asarray(embedding), sub_mask, labels, correct, paths["umap"],
                    f"OMI-{group} subtypes in the latent space (k={chosen_k}; ring = classification)")
    for c in range(chosen_k):
        paths[f"cluster_{c + 1}"] = os.path.join(out_dir, f"{tag}_cluster{c + 1}_vs_rest_mean_beat.png")
        plot_cluster_vs_rest(beats, labels, paths[f"cluster_{c + 1}"], c, fs, group)
    paths["overview"] = os.path.join(out_dir, f"{tag}_cluster_mean_beats_overview.png")
    plot_cluster_overview(beats, labels, paths["overview"], fs, group)

    # probability evolution within each cluster ---------------------------------------
    if probs is not None:
        probs_idx = np.asarray(probs, dtype=float)[idx]                     # aligned with beats/labels
        for c in range(chosen_k):
            m = labels == c
            p_c, b_c = probs_idx[m], beats[m]
            counts = probability_bin_counts(p_c)
            if sum(1 for n in counts if n >= min_n_prob_bin) < 2:
                print(f"  cluster {c + 1}: probability-evolution plot skipped (per-bin n = {counts})")
                continue
            key = f"cluster_{c + 1}_probability_bins"
            paths[key] = os.path.join(out_dir, f"{tag}_cluster{c + 1}_probability_bins_mean_beat.png")
            plot_probability_evolution(b_c, p_c, paths[key], fs, f"{group} cluster {c + 1}")
            print(f"  cluster {c + 1}: saved {paths[key]}")

    # per-cluster summary ------------------------------------------------------------
    rows = []
    for c in range(chosen_k):
        m = labels == c
        n_c, k_c = int(m.sum()), int(correct[m].sum())
        lo, hi = wilson_ci(k_c, n_c)
        row = dict(cluster=c + 1, n=n_c, correct=k_c, accuracy_pct=100 * k_c / n_c,
                   acc_ci_low=100 * lo, acc_ci_high=100 * hi)
        if meta is not None:
            row["median_hr"] = meta.loc[m, "hr"].median()
            row["median_qrs_ms"] = ((meta.loc[m, "qoff"] - meta.loc[m, "qon"]) * 1000 / fs).median()
        for cls, name in enumerate(class_names):
            row[f"true: {name}"] = int((y_true[idx][m] == cls).sum())
        for cls, name in enumerate(class_names):
            row[f"pred: {name}"] = int((y_pred[idx][m] == cls).sum())
        for col in DEMOGRAPHICS:
            if col in df.columns:
                vals = pd.to_numeric(df.loc[idx[m], col], errors="coerce")
                row[f"mean {col}"] = vals.mean() if vals.notna().any() else np.nan
        rows.append(row)
    summary = pd.DataFrame(rows)
    p_het = accuracy_heterogeneity_p(labels, correct, seed=seed)
    print(f"\n  per-cluster classification (permutation p for accuracy differing between clusters = {p_het:.3f}):")
    print(summary.round(1).to_string(index=False))
    summary["accuracy_heterogeneity_p"] = p_het
    paths["summary"] = os.path.join(out_dir, f"{tag}_cluster_summary.csv")
    summary.to_csv(paths["summary"], index=False)

    # biomarker table ------------------------------------------------------------------
    if meta is None:
        print("\n  biomarker table skipped: it needs QRS / T fiducials in ms, which the precomputed "
              "heart-rate-normalised median beats do not provide")
        table = pd.DataFrame()
    else:
        table = cluster_feature_table(feature_frame(beats, meta), labels)
    if len(table):
        paths["features"] = os.path.join(out_dir, f"{tag}_cluster_features.csv")
        table.to_csv(paths["features"], index=False)
        print("\n  top features per cluster (one vs rest; novel = morphology-texture features):")
        for c in range(chosen_k):
            sub = table[table["cluster"] == c + 1]
            sub = sub.reindex((sub["auroc"] - 0.5).abs().sort_values(ascending=False).index).head(8)
            print(f"  cluster {c + 1}:")
            print(sub[["feature", "lead", "novel", "auroc", "cohen_d", "p", "fdr"]].round(3).to_string(index=False))

    pd.DataFrame({"row_in_test_set": idx, "cluster": labels + 1, "correct": correct}).to_csv(
        os.path.join(out_dir, f"{tag}_cluster_assignments.csv"), index=False)
    print(f"\n  saved OMI-{group} subtyping outputs to {out_dir}")
    return paths
=======
"""Subtype the OMI (true class 2) NSTEMIs and, separately, the OMI STEMIs of a test set from
their median-beat morphology (run_nstemi_subtyping is called once per group).

Pipeline (called from coral_ordinal_inference_3class.py after the model is evaluated):

1. select the class-2 (OMI) test recordings of the group: NSTEMI (and, as elsewhere in this repo, UAP)
   or STEMI;
2. get a median beat per recording: either precomputed (make_median_beats.py -> *_median.npy,
   heart-rate-normalised NeuroKit2 beats; no fiducials, so no biomarker table) or extracted here
   with NeuroKit2 (src/data/ecg/median_beats.py; adds fiducials and the biomarker table);
3. k-means on the median beats -- each beat is downsampled to 100 Hz, scaled by its overall RMS
   (so voltage does not drive the clusters), z-scored per sample point and reduced with PCA
   (90% of variance); k is chosen by silhouette unless given, and the chosen k is checked for
   stability with bootstrap re-clustering (adjusted Rand index);
4. UMAP of the model's latent space (test-set embedding) with each recording of the group drawn as a ring
   (green = correctly classified, red = misclassified) around a dot coloured by its k-means
   cluster, over all other test recordings in grey;
5. mean median beat per cluster against the mean of all the other clusters (one vs rest);
6. within each cluster, mean median beat binned by the model's predicted P(class 2), to see whether
   the beat morphology "evolves" with the OMI score inside a single, morphologically similar cluster
   (pooling the whole group washes this out -- see plot_probability_evolution);
7. biomarker table: waveform features (incl. QRS "slurring" measures) for each cluster vs rest,
   Mann-Whitney U / AUROC / Cohen's d with Benjamini-Hochberg FDR, and per-cluster accuracy
   (Wilson CI) with a permutation test for accuracy differing between clusters.

Caveats: k-means always returns k groups, so look at the silhouette / stability that are printed
before reading anything into the clusters; with few NSTEMIs per cluster the bands are wide.
The clusters can also reflect age, sex, bundle-branch block or heart rate rather than an
ischaemic subtype -- the summary table reports heart rate and QRS duration per cluster.
The p / FDR values in the cluster-vs-rest feature table are DESCRIPTIVE only: the clusters were
formed from the same beats, so features that describe the shapes will differ by construction.
Use AUROC / Cohen's d to see what defines a cluster, and confirm candidate biomarkers in
independent data (e.g. the training set) before claiming a subtype.
T-wave end is the least reliable fiducial (t_area / t_peak_amp are approximate).
"""

import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from scipy.stats import mannwhitneyu
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import adjusted_rand_score, silhouette_score
from sklearn.preprocessing import StandardScaler

from src.data.ecg.median_beats import (FEATURE_NAMES, LEADS, NOVEL, PRE, WIN, extract_median_beats,
                                       feature_frame)

LAYOUT = [[0, 3, 6, 9], [1, 4, 7, 10], [2, 5, 8, 11]]      # 3 x 4 clinical lead layout
NSTEMI_LABELS = ["NSTEMI", "UAP"]                            # same grouping as evaluate() in the script
# predicted-probability bins used by plot_probability_evolution / probability_bin_counts
PROB_BIN_EDGES = [0.0, 0.33, 0.66, 1.00]
# cluster colours avoid red / green, which are reserved for the correct / misclassified rings
CLUSTER_COLORS = ["#2a78d6", "#eda100", "#4a3aa7", "#e87ba4", "#52514e", "#86b6ef"]
GOOD, BAD = "#0ca30c", "#d03b3b"
INK, INK2, MUTED, GRID, GREY = "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7"
FONT = {"font.size": 12, "axes.titlesize": 13, "axes.labelsize": 12, "legend.fontsize": 11}
DEMOGRAPHICS = ["age", "Age", "Alder", "sex", "Sex", "Kjonn", "Kjønn"]


def group_mask(df, y_true, group="NSTEMI", stemi_column="Indikasjon"):
    """Boolean mask of test rows that are OMI (true class 2) AND of the given group ("NSTEMI" or
    "STEMI"), using the same conventions as evaluate() in the script."""
    if group not in ("NSTEMI", "STEMI"):
        raise ValueError(f"group must be 'NSTEMI' or 'STEMI', got {group!r}")
    is_omi = np.asarray(y_true) == 2
    col = df[stemi_column].reset_index(drop=True)
    if col.dtype == bool or np.issubdtype(col.dtype, np.integer):
        return (col.values.astype(int) == (1 if group == "STEMI" else 0)) & is_omi   # 1 = STEMI
    up = col.astype(str).str.upper()
    return (up.isin(NSTEMI_LABELS) if group == "NSTEMI" else (up == "STEMI")).values & is_omi


# ---------------------------------------------------------------------------
# Clustering
# ---------------------------------------------------------------------------

def cluster_representation(beats):
    """(n, 12, WIN) median beats -> PCA scores used by k-means."""
    x = beats[:, :, ::max(beats.shape[2] // 80, 1)]                    # ~80 points (100 Hz for WIN beats)
    x = x /(np.sqrt((x ** 2).mean(axis=(1, 2), keepdims=True)) + 1e-9)
    x = StandardScaler().fit_transform(x.reshape(len(x), -1))
    pca = PCA(n_components=min(30, len(x) - 1, x.shape[1]), random_state=0).fit(x)
    n_comp = int(np.searchsorted(np.cumsum(pca.explained_variance_ratio_), 0.90) + 1)
    return pca.transform(x)[:, :n_comp]


def choose_k(z, k=0, seed=42):
    """Silhouette scan over k = 2..6 (bounded by n); returns chosen k, its labels, and the scan table."""
    kmax = max(2, min(6, len(z) // 8))
    scan = []
    for kk in range(2, kmax + 1):
        km = KMeans(n_clusters=kk, n_init=50, random_state=seed).fit(z)
        scan.append(dict(k=kk, silhouette=silhouette_score(z, km.labels_), inertia=km.inertia_))
    scan = pd.DataFrame(scan)
    chosen = int(k) if k else int(scan.loc[scan["silhouette"].idxmax(), "k"])
    labels = KMeans(n_clusters=chosen, n_init=50, random_state=seed).fit(z).labels_
    return chosen, labels, scan


def stability(z, labels, k, n_boot=100, seed=42):
    """Mean / SD adjusted Rand index between the full clustering and bootstrap re-clusterings."""
    rng = np.random.default_rng(seed)
    aris = []
    for _ in range(n_boot):
        idx = rng.integers(0, len(z), len(z))
        km = KMeans(n_clusters=k, n_init=10, random_state=int(rng.integers(1 << 30))).fit(z[idx])
        aris.append(adjusted_rand_score(labels, km.predict(z)))
    return float(np.mean(aris)), float(np.std(aris))


# ---------------------------------------------------------------------------
# Statistics helpers
# ---------------------------------------------------------------------------

def wilson_ci(k, n, z=1.96):
    if n == 0:
        return np.nan, np.nan
    p = k / n
    denom = 1 + z ** 2 / n
    centre = (p + z ** 2 / (2 * n)) / denom
    half = z * np.sqrt(p * (1 - p) / n + z ** 2 / (4 * n ** 2)) / denom
    return centre - half, centre + half


def bh_fdr(p):
    p = np.asarray(p, float)
    out = np.full_like(p, np.nan)
    ok = np.isfinite(p)
    order = np.argsort(p[ok])
    q = p[ok][order] * ok.sum() / (np.arange(ok.sum()) + 1)
    q = np.minimum.accumulate(q[::-1])[::-1]
    tmp = np.empty(ok.sum())
    tmp[order] = np.clip(q, 0, 1)
    out[ok] = tmp
    return out


def accuracy_heterogeneity_p(clusters, correct, n_perm=5000, seed=42):
    """Permutation p-value for the chi-square statistic of (cluster x correct/incorrect)."""
    rng = np.random.default_rng(seed)
    correct = np.asarray(correct, bool)

    def stat(cor):
        p_all, s = cor.mean(), 0.0
        for c in np.unique(clusters):
            m = clusters == c
            for obs, exp in ((cor[m].sum(), p_all * m.sum()), ((~cor[m]).sum(), (1 - p_all) * m.sum())):
                if exp > 0:
                    s += (obs - exp) ** 2 / exp
        return s

    if correct.all() or (~correct).all():
        return 1.0
    obs = stat(correct)
    perm = np.array([stat(rng.permutation(correct)) for _ in range(n_perm)])
    return float((1 + (perm >= obs).sum()) / (n_perm + 1))


def cluster_feature_table(feats, clusters):
    """One-vs-rest comparison of every waveform feature for every cluster."""
    rows = []
    for c in np.unique(clusters):
        inside = clusters == c
        block = []
        for name in FEATURE_NAMES:
            v = feats[name].to_numpy()
            a, b = v[inside & np.isfinite(v)], v[~inside & np.isfinite(v)]
            if len(a) < 3 or len(b) < 3 or (np.ptp(np.r_[a, b]) == 0):
                continue
            u, p = mannwhitneyu(a, b, alternative="two-sided")
            pooled = np.sqrt(((len(a) - 1) * a.var(ddof=1) + (len(b) - 1) * b.var(ddof=1)) / (len(a) + len(b) - 2))
            feat, lead = name.split("|")
            block.append(dict(cluster=c + 1, feature=feat, lead=lead, novel=feat in NOVEL, n_in=len(a), n_out=len(b),
                              mean_in=a.mean(), mean_out=b.mean(), auroc=u / (len(a) * len(b)),
                              cohen_d=(a.mean() - b.mean()) / pooled if pooled > 0 else np.nan, p=p))
        block = pd.DataFrame(block)
        if len(block):
            block["fdr"] = bh_fdr(block["p"].to_numpy())
            rows.append(block)
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()


# ---------------------------------------------------------------------------
# Plots
# ---------------------------------------------------------------------------

def _style(ax):
    ax.set_facecolor("#fcfcfb")
    ax.grid(True, color=GRID, lw=0.6)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GREY)
    ax.tick_params(colors=MUTED)


def plot_umap_rings(embedding, is_nstemi, clusters, correct, path, title):
    """embedding: (N_test, 2). is_nstemi: mask over the test set (True where `clusters` / `correct` apply)."""
    with plt.rc_context(FONT):
        fig, ax = plt.subplots(figsize=(10, 8))
        fig.patch.set_facecolor("#fcfcfb")
        _style(ax)
        rest = ~is_nstemi
        ax.scatter(embedding[rest, 0], embedding[rest, 1], s=8, color=GREY, alpha=0.35, linewidths=0, zorder=1)
        pts = embedding[is_nstemi]
        ax.scatter(pts[:, 0], pts[:, 1], s=210, c=[GOOD if c else BAD for c in correct], linewidths=0, zorder=3)
        ax.scatter(pts[:, 0], pts[:, 1], s=85, c=[CLUSTER_COLORS[c % len(CLUSTER_COLORS)] for c in clusters],
                   edgecolors="#fcfcfb", linewidths=0.8, zorder=4)
        handles = [Line2D([], [], marker="o", ls="", markersize=9, markerfacecolor=CLUSTER_COLORS[c % 6],
                          markeredgecolor="none", label=f"cluster {c + 1} (n={(clusters == c).sum()})")
                   for c in np.unique(clusters)]
        handles += [Line2D([], [], marker="o", ls="", markersize=12, markerfacecolor="none", markeredgecolor=GOOD,
                           markeredgewidth=3, label=f"correct (n={int(correct.sum())})"),
                    Line2D([], [], marker="o", ls="", markersize=12, markerfacecolor="none", markeredgecolor=BAD,
                           markeredgewidth=3, label=f"misclassified (n={int((~correct).sum())})"),
                    Line2D([], [], marker="o", ls="", markersize=5, markerfacecolor=GREY, markeredgecolor="none",
                           label="other test recordings")]
        ax.legend(handles=handles, loc="best", frameon=True, framealpha=0.85)
        ax.set_xlabel("UMAP 1"); ax.set_ylabel("UMAP 2"); ax.set_title(title)
        fig.tight_layout()
        fig.savefig(path, dpi=150)
        plt.close(fig)


def _time_axis(n_samples, fs):
    """x values and label for a median beat: ms from the R-peak for the WIN-sample beats of
    extract_median_beats, otherwise % of the (heart-rate normalised) NeuroKit2 beat."""
    if n_samples == WIN:
        return (np.arange(WIN) - PRE) * 1000 / fs, "ms from R-peak anchor"
    return np.linspace(0, 100, n_samples), "% of beat (window normalised to heart rate)"


def _lead_grid(title, ylabel, xlabel):
    fig, axes = plt.subplots(3, 4, figsize=(17, 9), sharex=True)
    fig.patch.set_facecolor("#fcfcfb")
    for r in range(3):
        for c in range(4):
            ax = axes[r, c]
            _style(ax)
            ax.set_title(LEADS[LAYOUT[r][c]], loc="left", fontsize=12, color=INK)
            if c == 0:
                ax.set_ylabel(ylabel, fontsize=10, color=INK2)
            if r == 2:
                ax.set_xlabel(xlabel, fontsize=10, color=INK2)
    fig.suptitle(title, fontsize=14, color=INK)
    return fig, axes


def plot_cluster_vs_rest(beats, clusters, path, cluster, fs, group="NSTEMI"):
    t, xlabel = _time_axis(beats.shape[2], fs)
    inside = clusters == cluster
    fig, axes = _lead_grid(f"OMI-{group} subtype: cluster {cluster + 1} vs all other clusters (mean median beat)",
                           "amplitude (a.u.)", xlabel)
    for r in range(3):
        for c in range(4):
            lead = LAYOUT[r][c]
            for mask, color, ls, lw, name in ((~inside, INK2, "--", 1.3, "other clusters"),
                                              (inside, CLUSTER_COLORS[cluster % 6], "-", 1.8, f"cluster {cluster + 1}")):
                x = beats[mask, lead]
                mean = np.nanmean(x, 0)
                se = np.sqrt(np.nanvar(x, 0, ddof=1) / len(x)) if len(x) > 1 else np.zeros_like(mean)
                axes[r, c].plot(t, mean, color=color, ls=ls, lw=lw, label=f"{name} (n={mask.sum()})")
                axes[r, c].fill_between(t, mean - 1.96 * se, mean + 1.96 * se, color=color, alpha=0.14, lw=0)
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=2, frameon=False, fontsize=11, labelcolor=INK2)
    fig.tight_layout(rect=[0, 0.04, 1, 0.97])
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_detected_vs_missed(beats, detected, path, fs, group="NSTEMI"):
    """Joint mean median beat (shaded 95% CI over recordings) of the OMI recordings of `group` that the
    model detected (predicted class 2) vs those it missed. beats: (n, 12, T); detected: (n,) bool."""
    t, xlabel = _time_axis(beats.shape[2], fs)
    detected = np.asarray(detected, bool)
    fig, axes = _lead_grid(f"OMI-{group}: detected vs missed by the model (mean median beat, 95% CI)",
                           "amplitude (a.u.)", xlabel)
    for r in range(3):
        for c in range(4):
            for mask, color, name in ((detected, GOOD, "detected"), (~detected, BAD, "missed")):
                x = beats[mask, LAYOUT[r][c]]
                mean = np.nanmean(x, 0)
                se = np.sqrt(np.nanvar(x, 0, ddof=1) / len(x)) if len(x) > 1 else np.zeros_like(mean)
                axes[r, c].plot(t, mean, color=color, lw=1.8, label=f"{name} (n={mask.sum()})")
                axes[r, c].fill_between(t, mean - 1.96 * se, mean + 1.96 * se, color=color, alpha=0.18, lw=0)
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=2, frameon=False, fontsize=11, labelcolor=INK2)
    fig.tight_layout(rect=[0, 0.04, 1, 0.97])
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_controls_vs_missed(series, path, fs):
    """series: list of (name, color, beats (n, 12, T)). Mean median beat per lead with a shaded 95% CI."""
    t, xlabel = _time_axis(series[0][2].shape[2], fs)
    fig, axes = _lead_grid("Controls vs OMI missed by the model (mean median beat, 95% CI)",
                           "amplitude (a.u.)", xlabel)
    for r in range(3):
        for c in range(4):
            for name, color, b in series:
                x = b[:, LAYOUT[r][c]]
                mean = np.nanmean(x, 0)
                se = np.sqrt(np.nanvar(x, 0, ddof=1) / len(x)) if len(x) > 1 else np.zeros_like(mean)
                axes[r, c].plot(t, mean, color=color, lw=1.8, label=f"{name} (n={len(b)})")
                axes[r, c].fill_between(t, mean - 1.96 * se, mean + 1.96 * se, color=color, alpha=0.16, lw=0)
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=len(h), frameon=False, fontsize=11, labelcolor=INK2)
    fig.tight_layout(rect=[0, 0.04, 1, 0.97])
    fig.savefig(path, dpi=150)
    plt.close(fig)


def run_controls_vs_missed(df, y_true, y_pred, median_beats, out_dir, stemi_column="Indikasjon", fs=500, min_n=2):
    """Compare the median beat of healthy controls (true class 0) with the OMI-STEMI and OMI-NSTEMI
    recordings the model missed (true class 2, predicted class 0 or 1). median_beats: (N, 12, T') for
    all rows of df, NaN where extraction failed. Returns a dict of output paths."""
    os.makedirs(out_dir, exist_ok=True)
    df = df.reset_index(drop=True)
    y_true, y_pred = np.asarray(y_true).astype(int), np.asarray(y_pred).astype(int)
    if len(median_beats) != len(df):
        print(f"\nControls-vs-missed plot skipped: {len(median_beats)} median beats vs {len(df)} test rows")
        return {}
    usable = ~np.isnan(median_beats).any(axis=(1, 2))
    missed = (y_true == 2) & (y_pred != 2)

    masks = [("Controls", INK2, y_true == 0)]
    if stemi_column in df.columns:
        masks += [("Missed OMI-STEMI", BAD, missed & group_mask(df, y_true, "STEMI", stemi_column)),
                  ("Missed OMI-NSTEMI", CLUSTER_COLORS[1], missed & group_mask(df, y_true, "NSTEMI", stemi_column))]
    else:
        masks += [("Missed OMI", BAD, missed)]

    print(f"\n{'=' * 60}\nCONTROLS vs MISSED OMI")
    series = []
    for name, color, m in masks:
        n = int((m & usable).sum())
        print(f"  {name}: {n} usable median beats ({int(m.sum())} recordings)")
        if n >= min_n:
            series.append((name, color, median_beats[m & usable]))
    if len(series) < 2 or series[0][0] != "Controls":
        print("  plot skipped: need controls and at least one missed group with >= 2 usable beats")
        return {}

    path = os.path.join(out_dir, "controls_vs_missed_omi_mean_beat.png")
    plot_controls_vs_missed(series, path, fs)
    print(f"  saved {path}")
    return {"controls_vs_missed": path}


def plot_probability_evolution(beats, probs, path, fs, group="STEMI", edges=PROB_BIN_EDGES):
    """beats: (n, 12, T) median beats; probs: (n,) predicted P(class 2). One line per predicted-
    probability bin (PROB_BIN_EDGES by default: 0.0-0.1 in grey, 0.1-0.3 .. 0.9-1.0 in darkening red)
    showing the mean beat (no CI) in every lead, to show how the beat "evolves" with the OMI score."""
    edges = np.asarray(edges, dtype=float)
    cmap = plt.get_cmap("Reds")
    n_red = len(edges) - 2                                                # bins after the grey 0.0-0.1 one
    bins = []
    for i in range(len(edges) - 1):
        lo, hi = edges[i], edges[i + 1]
        m = (probs >= lo) & ((probs < hi) if hi < 1.0 else (probs <= hi))
        if m.sum() == 0:
            continue
        color = GREY if i == 0 else cmap(0.3 + 0.7 * (i - 1) / max(n_red - 1, 1))   # i=1 lightest, last darkest
        bins.append((lo, hi, color, m))

    t, xlabel = _time_axis(beats.shape[2], fs)
    fig, axes = _lead_grid(f"OMI-{group}: median beat by predicted OMI probability (class-2 score)",
                           "amplitude (a.u.)", xlabel)
    for r in range(3):
        for c in range(4):
            lead = LAYOUT[r][c]
            for lo, hi, color, m in bins:
                axes[r, c].plot(t, np.nanmean(beats[m, lead], 0), color=color, lw=1.6,
                                label=f"{lo:.1f}-{hi:.1f} (n={int(m.sum())})")
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=5, frameon=False, fontsize=9, labelcolor=INK2)
    fig.tight_layout(rect=[0, 0.07, 1, 0.97])
    fig.savefig(path, dpi=150)
    plt.close(fig)


def probability_bin_counts(probs, edges=PROB_BIN_EDGES):
    """probs: (n,) predicted P(class 2). Count of recordings in each bin of `edges` (PROB_BIN_EDGES
    by default)."""
    edges = np.asarray(edges, dtype=float)
    return [int(((probs >= edges[i]) & ((probs < edges[i + 1]) if edges[i + 1] < 1.0
                                        else (probs <= edges[i + 1]))).sum())
            for i in range(len(edges) - 1)]


def run_probability_evolution(df, y_true, probs, median_beats, out_dir, stemi_column="Indikasjon",
                              fs=500, min_n=3):
    """Plot the OMI-STEMI and, separately, OMI-NSTEMI median beat binned by the model's predicted
    P(class 2) (see plot_probability_evolution). Both groups are restricted to true class-2 (OMI)
    recordings, as in group_mask. probs: (N,) predicted P(class 2) for every row of df; median_beats:
    (N, 12, T') aligned to df (e.g. from load_median_beats), NaN where extraction failed.
    Returns a dict of output paths."""
    os.makedirs(out_dir, exist_ok=True)
    df = df.reset_index(drop=True)
    y_true, probs = np.asarray(y_true).astype(int), np.asarray(probs, dtype=float)
    if stemi_column not in df.columns:
        print(f"\nOMI probability-evolution plot skipped: column '{stemi_column}' not found in the test labels")
        return {}
    if len(median_beats) != len(df):
        print(f"\nOMI probability-evolution plot skipped: {len(median_beats)} median beats but "
              f"the test set has {len(df)} rows")
        return {}
    usable = ~np.isnan(median_beats).any(axis=(1, 2))

    print(f"\n{'=' * 60}\nOMI PROBABILITY EVOLUTION (median beat by predicted class-2 score)")
    paths = {}
    for group in ("STEMI", "NSTEMI"):
        m = group_mask(df, y_true, group, stemi_column) & usable
        counts = probability_bin_counts(probs[m])
        print(f"  OMI-{group}: {int(m.sum())} usable recordings; per-bin n ({PROB_BIN_EDGES}) = {counts}")
        if sum(1 for n in counts if n >= min_n) < 2:
            print(f"    fewer than 2 bins with >= {min_n} recordings -- skipping")
            continue
        tag = group.lower()
        path = os.path.join(out_dir, f"{tag}_probability_bins_mean_beat.png")
        plot_probability_evolution(median_beats[m], probs[m], path, fs, group)
        paths[f"probability_bins_{tag}"] = path
        print(f"    saved {path}")
    return paths


def plot_cluster_overview(beats, clusters, path, fs, group="NSTEMI"):
    t, xlabel = _time_axis(beats.shape[2], fs)
    fig, axes = _lead_grid(f"OMI-{group} subtypes: mean median beat per cluster (95% CI)", "amplitude (a.u.)", xlabel)
    for r in range(3):
        for c in range(4):
            for k in np.unique(clusters):
                x = beats[clusters == k, LAYOUT[r][c]]
                mean = np.nanmean(x, 0)
                se = np.sqrt(np.nanvar(x, 0, ddof=1) / len(x)) if len(x) > 1 else np.zeros_like(mean)
                axes[r, c].plot(t, mean, color=CLUSTER_COLORS[k % 6], lw=1.6,
                                label=f"cluster {k + 1} (n={(clusters == k).sum()})")
                axes[r, c].fill_between(t, mean - 1.96 * se, mean + 1.96 * se, color=CLUSTER_COLORS[k % 6],
                                        alpha=0.14, lw=0)
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=len(h), frameon=False, fontsize=11, labelcolor=INK2)
    fig.tight_layout(rect=[0, 0.04, 1, 0.97])
    fig.savefig(path, dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Orchestration
# ---------------------------------------------------------------------------

def load_median_beats(path):
    """Load a *_median.npy written by make_median_beats.py ((N, 250, 12)) as (N, 12, 250)."""
    return np.load(path).transpose(0, 2, 1)


def run_nstemi_subtyping(X_raw, df, y_true, y_pred, embedding, out_dir, stemi_column="Indikasjon",
                         class_names=None, k=0, fs=500, seed=42, min_n=20, median_beats=None, group="NSTEMI",
                         probs=None, min_n_prob_bin=2):
    """Cluster the OMI (true class 2) recordings of one group, `group` = "NSTEMI" (incl. UAP) or "STEMI".

    X_raw: (N, T, 12) unscaled test ECGs; df: test label DataFrame (same row order);
    y_true / y_pred: (N,) integer classes; embedding: (N, 2) UMAP of the test-set latent space.
    median_beats: optional precomputed (N, 12, T') median beats for ALL rows of df (NaN where
    extraction failed, e.g. from load_median_beats). When given, X_raw is not used (may be None) and
    the fiducial-based outputs (heart rate / QRS duration in the summary, biomarker table) are
    skipped, because the heart-rate-normalised beats carry no millisecond scale.
    probs: optional (N,) predicted P(class 2) for every row of df. When given, each cluster also gets
    its own median-beat-by-predicted-probability plot (see plot_probability_evolution), since pooling
    a whole group can average away trends that only show up within a morphologically similar cluster.
    Returns a dict of output paths (empty if there were too few usable recordings)."""
    os.makedirs(out_dir, exist_ok=True)
    tag = group.lower()                                                  # output filename prefix
    df = df.reset_index(drop=True)
    y_true, y_pred = np.asarray(y_true).astype(int), np.asarray(y_pred).astype(int)
    class_names = class_names or [str(c) for c in range(int(max(y_true.max(), y_pred.max())) + 1)]

    if stemi_column not in df.columns:
        print(f"\n{group} subtyping skipped: column '{stemi_column}' not found in the test labels")
        return {}
    in_group = group_mask(df, y_true, group, stemi_column)
    print(f"\n{'=' * 60}\nOMI-{group} SUBTYPING: {in_group.sum()} class-2 {group} recordings in the test set")
    if in_group.sum() < min_n:
        print(f"  fewer than {min_n} -- skipping (clustering would not be meaningful)")
        return {}

    idx = np.where(in_group)[0]
    if median_beats is not None:
        if len(median_beats) != len(df):
            print(f"  median beats have {len(median_beats)} rows but the test set has {len(df)} -- skipping")
            return {}
        beats, meta = np.asarray(median_beats[idx], dtype=np.float32), None
        usable = ~np.isnan(beats).any(axis=(1, 2))
        print(f"  precomputed median beat available for {usable.sum()}/{len(idx)}")
    else:
        beats, meta = extract_median_beats(X_raw[idx], fs=fs)
        usable = meta["ok"].to_numpy()
        print(f"  median beat extracted for {usable.sum()}/{len(idx)}; fiducials plausible for "
              f"{int(meta['fiducials_ok'].sum())}")
    if usable.sum() < min_n:
        print("  too few usable beats -- skipping")
        return {}

    idx, beats = idx[usable], beats[usable]
    meta = meta[usable].reset_index(drop=True) if meta is not None else None
    sub_mask = np.zeros(len(df), dtype=bool)
    sub_mask[idx] = True
    correct = y_true[idx] == y_pred[idx]

    paths = {}
    if correct.sum() >= 2 and (~correct).sum() >= 2:
        paths["detected_vs_missed"] = os.path.join(out_dir, f"{tag}_detected_vs_missed_mean_beat.png")
        plot_detected_vs_missed(beats, correct, paths["detected_vs_missed"], fs, group)
    else:
        print(f"  detected-vs-missed plot skipped: {int(correct.sum())} detected / {int((~correct).sum())} missed "
              f"(need at least 2 of each)")

    z = cluster_representation(beats)
    chosen_k, labels, scan = choose_k(z, k=k, seed=seed)
    print("  k-means scan on PCA(90% var) of the median beats:")
    print(scan.round(3).to_string(index=False))
    order = np.argsort(-np.bincount(labels))                            # cluster 1 = largest
    labels = np.argsort(order)[labels]
    ari_mean, ari_sd = stability(z, labels, chosen_k, seed=seed)
    sil = float(scan.loc[scan["k"] == chosen_k, "silhouette"].iloc[0]) if chosen_k in scan["k"].values else np.nan
    print(f"  chosen k={chosen_k}: silhouette={sil:.3f}, bootstrap stability ARI={ari_mean:.2f} +- {ari_sd:.2f} "
          f"(silhouette < ~0.15 or ARI < ~0.6 means weak structure: treat as a continuum, not subtypes)")

    paths["umap"] = os.path.join(out_dir, f"{tag}_umap_clusters_correctness.png")
    plot_umap_rings(np.asarray(embedding), sub_mask, labels, correct, paths["umap"],
                    f"OMI-{group} subtypes in the latent space (k={chosen_k}; ring = classification)")
    for c in range(chosen_k):
        paths[f"cluster_{c + 1}"] = os.path.join(out_dir, f"{tag}_cluster{c + 1}_vs_rest_mean_beat.png")
        plot_cluster_vs_rest(beats, labels, paths[f"cluster_{c + 1}"], c, fs, group)
    paths["overview"] = os.path.join(out_dir, f"{tag}_cluster_mean_beats_overview.png")
    plot_cluster_overview(beats, labels, paths["overview"], fs, group)

    # probability evolution within each cluster ---------------------------------------
    if probs is not None:
        probs_idx = np.asarray(probs, dtype=float)[idx]                     # aligned with beats/labels
        for c in range(chosen_k):
            m = labels == c
            p_c, b_c = probs_idx[m], beats[m]
            counts = probability_bin_counts(p_c)
            if sum(1 for n in counts if n >= min_n_prob_bin) < 2:
                print(f"  cluster {c + 1}: probability-evolution plot skipped (per-bin n = {counts})")
                continue
            key = f"cluster_{c + 1}_probability_bins"
            paths[key] = os.path.join(out_dir, f"{tag}_cluster{c + 1}_probability_bins_mean_beat.png")
            plot_probability_evolution(b_c, p_c, paths[key], fs, f"{group} cluster {c + 1}")
            print(f"  cluster {c + 1}: saved {paths[key]}")

    # per-cluster summary ------------------------------------------------------------
    rows = []
    for c in range(chosen_k):
        m = labels == c
        n_c, k_c = int(m.sum()), int(correct[m].sum())
        lo, hi = wilson_ci(k_c, n_c)
        row = dict(cluster=c + 1, n=n_c, correct=k_c, accuracy_pct=100 * k_c / n_c,
                   acc_ci_low=100 * lo, acc_ci_high=100 * hi)
        if meta is not None:
            row["median_hr"] = meta.loc[m, "hr"].median()
            row["median_qrs_ms"] = ((meta.loc[m, "qoff"] - meta.loc[m, "qon"]) * 1000 / fs).median()
        for cls, name in enumerate(class_names):
            row[f"true: {name}"] = int((y_true[idx][m] == cls).sum())
        for cls, name in enumerate(class_names):
            row[f"pred: {name}"] = int((y_pred[idx][m] == cls).sum())
        for col in DEMOGRAPHICS:
            if col in df.columns:
                vals = pd.to_numeric(df.loc[idx[m], col], errors="coerce")
                row[f"mean {col}"] = vals.mean() if vals.notna().any() else np.nan
        rows.append(row)
    summary = pd.DataFrame(rows)
    p_het = accuracy_heterogeneity_p(labels, correct, seed=seed)
    print(f"\n  per-cluster classification (permutation p for accuracy differing between clusters = {p_het:.3f}):")
    print(summary.round(1).to_string(index=False))
    summary["accuracy_heterogeneity_p"] = p_het
    paths["summary"] = os.path.join(out_dir, f"{tag}_cluster_summary.csv")
    summary.to_csv(paths["summary"], index=False)

    # biomarker table ------------------------------------------------------------------
    if meta is None:
        print("\n  biomarker table skipped: it needs QRS / T fiducials in ms, which the precomputed "
              "heart-rate-normalised median beats do not provide")
        table = pd.DataFrame()
    else:
        table = cluster_feature_table(feature_frame(beats, meta), labels)
    if len(table):
        paths["features"] = os.path.join(out_dir, f"{tag}_cluster_features.csv")
        table.to_csv(paths["features"], index=False)
        print("\n  top features per cluster (one vs rest; novel = morphology-texture features):")
        for c in range(chosen_k):
            sub = table[table["cluster"] == c + 1]
            sub = sub.reindex((sub["auroc"] - 0.5).abs().sort_values(ascending=False).index).head(8)
            print(f"  cluster {c + 1}:")
            print(sub[["feature", "lead", "novel", "auroc", "cohen_d", "p", "fdr"]].round(3).to_string(index=False))

    pd.DataFrame({"row_in_test_set": idx, "cluster": labels + 1, "correct": correct}).to_csv(
        os.path.join(out_dir, f"{tag}_cluster_assignments.csv"), index=False)
    print(f"\n  saved OMI-{group} subtyping outputs to {out_dir}")
    return paths
>>>>>>> Stashed changes
