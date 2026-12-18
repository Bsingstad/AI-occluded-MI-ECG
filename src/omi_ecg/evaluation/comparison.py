"""Compare cross-validated experiments: which model is best, and is the difference more than chance?"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from omi_ecg.data.labels import OMI_CLASS

REPORTED = {"omi/auprc": "auprc", "omi/auroc_STEMI_and_controls": "auroc_stemi",
            "omi/auroc_NSTEMI_and_controls": "auroc_nstemi", "omi/sensitivity": "sensitivity",
            "omi/specificity": "specificity", "omi/brier": "brier"}


def read_fold_metrics(experiment_dir):
    """One row per fold, one column per metric."""
    files = sorted(Path(experiment_dir).glob("*/metrics.json"))
    return pd.DataFrame({file.parent.name: json.loads(file.read_text()) for file in files}).T


def compare_experiments(results_dir, names=None, n_bootstrap=2000, seed=0):
    """Leaderboard of the experiments in `results_dir` (all, or only `names`), best OMI AUROC first.

    AUROC is computed per fold and averaged. Confidence intervals and differences to the best model come
    from a bootstrap that draws the same patients for every model (a paired comparison), separately within
    each fold. The intervals cover the choice of validation patients, not the randomness of training.

    The `vs_acute` columns do the same for OMI against acute cases without OMI, leaving out the controls. Use
    them when the controls were selected with a test that a model also uses, such as troponin.
    """
    directories = sorted({file.parents[1] for file in Path(results_dir).glob("*/*/metrics.json")
                          if names is None or file.parents[1].name in names})
    if not directories:
        raise FileNotFoundError(f"No finished folds in {results_dir}")
    folds = {directory.name: _read_predictions(directory) for directory in directories}
    _check_same_patients(folds)

    observed, replicates = bootstrap_auroc(list(folds.values()), n_bootstrap, seed)
    best = int(np.argmax(observed))
    acute_folds = [{fold: table[table["true_class"] > 0].reset_index(drop=True) for fold, table in tables.items()}
                   for tables in folds.values()]
    acute, acute_replicates = bootstrap_auroc(acute_folds, n_bootstrap, seed)
    best_acute = int(np.nanargmax(acute)) if np.isfinite(acute).any() else 0
    rows = []
    for i, directory in enumerate(directories):
        config = yaml.safe_load(next(directory.glob("*/config.yaml")).read_text(encoding="utf-8"))
        metrics = read_fold_metrics(directory)
        ci_low, ci_high = np.nanpercentile(replicates[:, i], [2.5, 97.5])
        gap_low, gap_high = np.nanpercentile(replicates[:, i] - replicates[:, best], [2.5, 97.5])
        acute_low, acute_high = np.nanpercentile(acute_replicates[:, i] - acute_replicates[:, best_acute],
                                                 [2.5, 97.5])
        rows.append({
            "experiment": directory.name, "backbone": config["model"]["name"], "head": config["head"]["name"],
            "folds": len(metrics), "auroc": observed[i], "auroc_sd": metrics["omi/auroc"].std(),
            "ci_low": ci_low, "ci_high": ci_high, "difference_to_best": observed[i] - observed[best],
            "difference_ci_low": gap_low, "difference_ci_high": gap_high,
            "clearly_worse_than_best": bool(gap_high < 0),
            "auroc_vs_acute": acute[i], "vs_acute_difference_to_best": acute[i] - acute[best_acute],
            "vs_acute_difference_ci_low": acute_low, "vs_acute_difference_ci_high": acute_high,
            "vs_acute_clearly_worse_than_best": bool(acute_high < 0),
            **{column: metrics[metric].mean() for metric, column in REPORTED.items() if metric in metrics}})
    return pd.DataFrame(rows).sort_values("auroc", ascending=False, ignore_index=True)


def bootstrap_auroc(experiments, n_bootstrap, seed):
    """Mean AUROC over folds for each experiment, and the same for every bootstrap sample.

    experiments: a list with one {fold: prediction table} per experiment, all with the same rows.
    Returns arrays of shape (experiments,) and (n_bootstrap, experiments). A bootstrap sample that has no OMI
    in one of the folds is NaN for every experiment.
    """
    rng = np.random.default_rng(seed)
    observed = np.zeros(len(experiments))
    replicates = np.zeros((n_bootstrap, len(experiments)))
    for fold, reference in experiments[0].items():
        groups = pd.factorize(reference["group"])[0]
        n_groups = groups.max() + 1
        curves = [_WeightedAUROC(tables[fold]["true_class"] == OMI_CLASS, tables[fold]["probability_omi"])
                  for tables in experiments]
        observed += [curve(np.ones(len(groups))) for curve in curves]
        for b in range(n_bootstrap):
            times_drawn = np.bincount(rng.integers(n_groups, size=n_groups), minlength=n_groups)
            replicates[b] += [curve(times_drawn[groups]) for curve in curves]
    return observed / len(experiments[0]), replicates / len(experiments[0])


class _WeightedAUROC:
    """AUROC with case weights. Sorting once makes thousands of bootstrap samples fast."""

    def __init__(self, truth, score):
        self.truth = np.asarray(truth, dtype=float)
        self.rank = np.unique(np.asarray(score), return_inverse=True)[1]

    def __call__(self, weights):
        positive = np.bincount(self.rank, weights * self.truth)
        negative = np.bincount(self.rank, weights * (1 - self.truth))
        below = np.cumsum(negative) - negative / 2  # ties count as half
        pairs = positive.sum() * negative.sum()
        return (positive * below).sum() / pairs if pairs else np.nan


def _read_predictions(experiment_dir):
    return {file.parent.name: pd.read_csv(file).sort_values("row", ignore_index=True)
            for file in sorted(experiment_dir.glob("*/predictions.csv"))}


def _check_same_patients(folds):
    (first_name, first), *others = folds.items()
    for name, other in others:
        same = first.keys() == other.keys() and all(
            first[fold][["row", "true_class"]].equals(other[fold][["row", "true_class"]]) for fold in first)
        if not same:
            raise ValueError(f"'{first_name}' and '{name}' were not scored on the same folds. "
                             "Finish all folds, or remove old results from the results folder.")
