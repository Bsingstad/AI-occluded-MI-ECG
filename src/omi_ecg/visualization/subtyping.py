"""Look for subtypes among the OMI recordings of the test set, from the shape of their median heartbeats.

`run_subtyping` is called once for NSTEMI (including unstable angina, UAP) and once for STEMI:

1. take the OMI recordings of the group and one median beat per recording;
2. cluster the beats with k-means. Beats are scaled by their overall RMS so voltage does not decide the
   clusters, standardised per sample point, and reduced with PCA (90% of the variance). k is chosen by the
   silhouette score, and its stability is checked by re-clustering bootstrap samples;
3. show the clusters and the correct / wrong classifications in the UMAP of the model's features;
4. plot the mean beat per cluster, for detected and missed OMI, and by predicted probability of OMI;
5. write a table with the accuracy per cluster (Wilson interval and permutation test) and, when beats with
   QRS and T-wave limits are used, the waveform features that set the clusters apart.

How to read the results:

* k-means always returns k groups. Check the printed silhouette and stability first.
* Clusters can reflect age, sex, bundle branch block or heart rate instead of an ischaemic subtype.
* The p and FDR values in the feature table are descriptive only, because the clusters were made from the
  same beats. Use AUROC and Cohen's d, and confirm candidate markers in independent data.
* The T-wave end is the least reliable limit, so t_area and t_peak_amp are approximate.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib import colormaps
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from scipy.stats import mannwhitneyu
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import adjusted_rand_score, silhouette_score
from sklearn.preprocessing import StandardScaler

from omi_ecg.data.ecg_files import LEADS
from omi_ecg.data.labels import CLASS_NAMES, OMI_CLASS, SUBGROUPS, diagnosis_mask
from omi_ecg.features.median_beats import FEATURE_NAMES, NOVEL, PRE, WIN, feature_frame

LEAD_LAYOUT = [0, 3, 6, 9, 1, 4, 7, 10, 2, 5, 8, 11]         # 3 x 4 clinical layout, row by row
PROBABILITY_BINS = [0.0, 0.1, 0.3, 0.5, 0.7, 0.9, 1.0]       # narrow at the extremes
CLUSTER_COLORS = ["#2a78d6", "#eda100", "#4a3aa7", "#e87ba4", "#52514e", "#86b6ef"]  # no red or green
CORRECT, WRONG = "#0ca30c", "#d03b3b"
INK, INK2, MUTED, GRID, GREY = "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7"
DEMOGRAPHICS = ["age", "Age", "Alder", "sex", "Sex", "Kjonn", "Kjønn"]


# ---------------------------------------------------------------------------
# Clustering
# ---------------------------------------------------------------------------

def cluster_representation(beats):
    """(n, 12, WIN) median beats -> PCA scores used by k-means."""
    x = beats[:, :, ::max(beats.shape[2] // 80, 1)]                    # ~80 points (100 Hz for WIN beats)
    x = x / (np.sqrt((x ** 2).mean(axis=(1, 2), keepdims=True)) + 1e-9)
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
# Statistics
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
# Figures
# ---------------------------------------------------------------------------

def plot_mean_beats(series, title, path, fs):
    """Mean median beat per lead with a 95% confidence band.

    series: list of (name, colour, beats) with beats of shape (recordings, 12, samples).
    """
    figure, axes, time = _lead_grid(title, series[0][2].shape[2], fs)
    for panel, lead in zip(axes, LEAD_LAYOUT, strict=True):
        for name, color, beats in series:
            values = beats[:, lead]
            mean = np.nanmean(values, axis=0)
            panel.plot(time, mean, color=color, lw=1.8, label=f"{name} (n={len(beats)})")
            if len(values) > 1:
                margin = 1.96 * np.sqrt(np.nanvar(values, axis=0, ddof=1) / len(values))
                panel.fill_between(time, mean - margin, mean + margin, color=color, alpha=0.15, lw=0)
    _save_with_legend(figure, axes[0], path)


def plot_beats_by_probability(beats, probabilities, title, path, fs):
    """Mean median beat per range of predicted OMI probability, to see how the beat changes with the score."""
    figure, axes, time = _lead_grid(title, beats.shape[2], fs)
    n_bins = len(PROBABILITY_BINS) - 1
    for i, in_bin in enumerate(_probability_bin_masks(probabilities)):
        if not in_bin.any():
            continue
        color = GREY if i == 0 else colormaps["Reds"](0.3 + 0.7 * (i - 1) / (n_bins - 2))
        label = f"{PROBABILITY_BINS[i]:.1f}-{PROBABILITY_BINS[i + 1]:.1f} (n={in_bin.sum()})"
        for panel, lead in zip(axes, LEAD_LAYOUT, strict=True):
            panel.plot(time, np.nanmean(beats[in_bin, lead], axis=0), color=color, lw=1.6, label=label)
    _save_with_legend(figure, axes[0], path)


def plot_cluster_map(embedding, rows, clusters, correct, title, path):
    """UMAP of the test set. `rows` are the clustered recordings: dot = cluster, ring = correct or wrong."""
    figure = Figure(figsize=(10, 8), layout="constrained")
    axes = figure.subplots()
    _style(axes)
    others = np.setdiff1d(np.arange(len(embedding)), rows)
    axes.scatter(*embedding[others].T, s=8, color=GREY, alpha=0.35, linewidths=0)
    axes.scatter(*embedding[rows].T, s=210, c=np.where(correct, CORRECT, WRONG), linewidths=0)
    axes.scatter(*embedding[rows].T, s=85, c=[_cluster_color(c) for c in clusters], edgecolors="white", linewidths=0.8)

    def entry(label, size, **style):
        return Line2D([], [], marker="o", ls="", markersize=size, label=label, **style)

    handles = [entry(f"cluster {c + 1} (n={(clusters == c).sum()})", 9, color=_cluster_color(c))
               for c in np.unique(clusters)]
    for name, color, mask in [("correct", CORRECT, correct), ("misclassified", WRONG, ~correct)]:
        handles.append(entry(f"{name} (n={mask.sum()})", 12, markerfacecolor="none", markeredgecolor=color,
                             markeredgewidth=3))
    handles.append(entry("other test recordings", 5, color=GREY))
    axes.legend(handles=handles, framealpha=0.85)
    axes.set(title=title, xlabel="UMAP 1", ylabel="UMAP 2")
    figure.savefig(path, dpi=150)


def _cluster_color(cluster):
    return CLUSTER_COLORS[cluster % len(CLUSTER_COLORS)]


def _probability_bin_masks(probabilities):
    """One mask per range in PROBABILITY_BINS. The upper limit only belongs to the last range."""
    return [(probabilities >= low) & ((probabilities < high) | (high == PROBABILITY_BINS[-1]))
            for low, high in zip(PROBABILITY_BINS[:-1], PROBABILITY_BINS[1:], strict=True)]


def _style(axes):
    axes.grid(True, color=GRID, lw=0.6)
    axes.set_axisbelow(True)
    axes.spines[["top", "right"]].set_visible(False)
    axes.spines[["left", "bottom"]].set_color(GREY)
    axes.tick_params(colors=MUTED)


def _lead_grid(title, n_samples, fs):
    """Figure with one panel per lead. Returns the figure, the 12 panels and the x values."""
    if n_samples == WIN:  # beats that kept their time scale
        time, label = (np.arange(WIN) - PRE) * 1000 / fs, "ms from R peak"
    else:
        time, label = np.linspace(0, 100, n_samples), "% of beat"
    figure = Figure(figsize=(17, 9), layout="constrained")
    grid = figure.subplots(3, 4, sharex=True)
    for panel, lead in zip(grid.flat, LEAD_LAYOUT, strict=True):
        _style(panel)
        panel.set_title(LEADS[lead], loc="left", color=INK)
    for panel in grid[:, 0]:
        panel.set_ylabel("amplitude (a.u.)", color=INK2)
    for panel in grid[-1]:
        panel.set_xlabel(label, color=INK2)
    figure.suptitle(title, fontsize=14, color=INK)
    return figure, list(grid.flat), time


def _save_with_legend(figure, panel, path):
    handles, labels = panel.get_legend_handles_labels()
    figure.legend(handles, labels, loc="outside lower center", ncols=len(labels), frameon=False)
    figure.savefig(path, dpi=150)


# ---------------------------------------------------------------------------
# Analysis
# ---------------------------------------------------------------------------

def plot_controls_and_missed(classes, predicted, diagnosis, beats, out_dir, fs, min_n=2):
    """Compare the mean beat of controls with that of the STEMI and NSTEMI recordings the model missed."""
    usable = ~np.isnan(beats).any(axis=(1, 2))
    missed = (classes == OMI_CLASS) & (predicted != OMI_CLASS)
    masks = [("Controls", INK2, classes == 0),
             ("Missed OMI-STEMI", WRONG, missed & diagnosis_mask(diagnosis, SUBGROUPS["STEMI"])),
             ("Missed OMI-NSTEMI", CLUSTER_COLORS[1], missed & diagnosis_mask(diagnosis, SUBGROUPS["NSTEMI"]))]
    series = [(name, color, beats[mask & usable]) for name, color, mask in masks if (mask & usable).sum() >= min_n]
    if len(series) < 2 or series[0][0] != "Controls":
        print("Controls and missed OMI: too few recordings for a plot")
        return None
    path = Path(out_dir) / "controls_vs_missed_omi_mean_beat.png"
    plot_mean_beats(series, "Controls and OMI missed by the model (mean median beat, 95% CI)", path, fs)
    return path


def run_subtyping(group, labels, classes, predicted, omi_probability, diagnosis, beats, embedding, out_dir, fs,
                  beat_info=None, n_clusters=None, seed=42, min_n=20, min_n_bin=2):
    """Cluster the OMI recordings of `group` ("NSTEMI" or "STEMI") and save figures and tables in `out_dir`.

    All inputs have one row per test recording. beats: (recordings, 12, samples), NaN where no beat was found.
    beat_info: the table from extract_median_beats; without it the waveform features are left out.
    Returns {name: figure path}, empty when there are fewer than `min_n` usable recordings.
    """
    out_dir, prefix = Path(out_dir), group.lower()
    in_group = (classes == OMI_CLASS) & diagnosis_mask(diagnosis, SUBGROUPS[group])
    rows = np.flatnonzero(in_group & ~np.isnan(beats).any(axis=(1, 2)))
    print(f"\nOMI-{group}: {in_group.sum()} recordings, {len(rows)} with a usable median beat")
    if len(rows) < min_n:
        print(f"  fewer than {min_n}: subtyping skipped")
        return {}
    beats, omi_probability, correct = beats[rows], omi_probability[rows], predicted[rows] == OMI_CLASS
    figures = {}

    def figure_path(name):
        figures[name] = out_dir / f"{prefix}_{name}.png"
        return figures[name]

    if min(correct.sum(), (~correct).sum()) >= 2:
        plot_mean_beats([("detected", CORRECT, beats[correct]), ("missed", WRONG, beats[~correct])],
                        f"OMI-{group}: detected and missed (mean median beat, 95% CI)",
                        figure_path("detected_vs_missed_mean_beat"), fs)

    clusters = _cluster(beats, n_clusters, seed)
    cluster_ids = np.unique(clusters)
    plot_cluster_map(embedding, rows, clusters, correct, f"OMI-{group} subtypes in the feature space",
                     figure_path("umap_clusters_correctness"))
    plot_mean_beats([(f"cluster {c + 1}", _cluster_color(c), beats[clusters == c]) for c in cluster_ids],
                    f"OMI-{group}: mean median beat per cluster (95% CI)",
                    figure_path("cluster_mean_beats_overview"), fs)
    for c in cluster_ids:
        inside = clusters == c
        plot_mean_beats([("other clusters", INK2, beats[~inside]),
                         (f"cluster {c + 1}", _cluster_color(c), beats[inside])],
                        f"OMI-{group}: cluster {c + 1} and all other clusters",
                        figure_path(f"cluster{c + 1}_vs_rest_mean_beat"), fs)
        # Per cluster, because pooling different beat shapes hides a trend with the predicted probability
        if sum(mask.sum() >= min_n_bin for mask in _probability_bin_masks(omi_probability[inside])) >= 2:
            plot_beats_by_probability(beats[inside], omi_probability[inside],
                                      f"OMI-{group} cluster {c + 1}: mean beat by predicted probability of OMI",
                                      figure_path(f"cluster{c + 1}_probability_bins_mean_beat"), fs)

    beat_info = None if beat_info is None else beat_info.iloc[rows].reset_index(drop=True)
    summary = _summarise_clusters(clusters, correct, predicted[rows], labels.iloc[rows], beat_info, fs)
    summary["accuracy_heterogeneity_p"] = accuracy_heterogeneity_p(clusters, correct, seed=seed)
    print(summary.round(3).to_string(index=False))
    summary.to_csv(out_dir / f"{prefix}_cluster_summary.csv", index=False)
    if beat_info is not None:
        features = cluster_feature_table(feature_frame(beats, beat_info), clusters)
        features.to_csv(out_dir / f"{prefix}_cluster_features.csv", index=False)
    pd.DataFrame({"row_in_test_set": rows, "cluster": clusters + 1, "correct": correct}).to_csv(
        out_dir / f"{prefix}_cluster_assignments.csv", index=False)
    return figures


def _cluster(beats, n_clusters, seed):
    """k-means clusters, numbered from the largest to the smallest."""
    scores = cluster_representation(beats)
    k, labels, scan = choose_k(scores, n_clusters or 0, seed)
    mean_ari, sd_ari = stability(scores, labels, k, seed=seed)
    print(scan.round(3).to_string(index=False))
    print(f"  k={k}, stability (adjusted Rand index) {mean_ari:.2f} +- {sd_ari:.2f}. A silhouette below about 0.15 or "
          "a stability below about 0.6 means weak structure: a continuum, not subtypes.")
    largest_first = np.argsort(-np.bincount(labels))
    return np.argsort(largest_first)[labels]


def _summarise_clusters(clusters, correct, predicted, labels, beat_info, fs):
    rows = []
    for c in np.unique(clusters):
        inside = clusters == c
        n, n_correct = int(inside.sum()), int(correct[inside].sum())
        low, high = wilson_ci(n_correct, n)
        row = {"cluster": c + 1, "n": n, "correct": n_correct, "accuracy_pct": 100 * n_correct / n,
               "acc_ci_low": 100 * low, "acc_ci_high": 100 * high}
        if beat_info is not None:
            row["median_hr"] = beat_info.loc[inside, "hr"].median()
            row["median_qrs_ms"] = ((beat_info["qoff"] - beat_info["qon"])[inside] * 1000 / fs).median()
        for k, name in enumerate(CLASS_NAMES):
            row[f"predicted: {name}"] = int((predicted[inside] == k).sum())
        for column in filter(labels.columns.__contains__, DEMOGRAPHICS):
            row[f"mean {column}"] = pd.to_numeric(labels.loc[inside, column], errors="coerce").mean()
        rows.append(row)
    return pd.DataFrame(rows)
