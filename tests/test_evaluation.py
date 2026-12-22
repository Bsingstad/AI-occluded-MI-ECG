import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import roc_auc_score

from omi_ecg.evaluation.comparison import _WeightedAUROC, bootstrap_auroc
from omi_ecg.evaluation.metrics import evaluate


def test_binary_and_three_class_models_are_scored_on_the_same_target():
    rng = np.random.default_rng(0)
    classes, three = rng.integers(0, 3, 200), rng.dirichlet([1, 1, 1], 200)
    two = np.stack([1 - three[:, 2], three[:, 2]], axis=1)
    assert evaluate(classes, three)["omi/auroc"] == evaluate(classes, two)["omi/auroc"]
    assert evaluate(classes, three)["omi/auroc"] == pytest.approx(roc_auc_score(classes == 2, three[:, 2]))


def test_sensitivity_and_subgroups():
    classes = np.array([0, 0, 1, 2, 2, 2])
    omi = np.array([0.1, 0.8, 0.2, 0.9, 0.7, 0.3])
    diagnosis = ["ingen", "ingen", "NSTEMI", "STEMI", "NSTEMI", "UAP"]
    metrics = evaluate(classes, np.stack([1 - omi, omi], axis=1), diagnosis)
    assert metrics["omi/sensitivity"] == pytest.approx(2 / 3)
    assert metrics["omi/specificity"] == pytest.approx(2 / 3)
    assert metrics["omi/auroc_STEMI_and_controls"] == 1
    assert metrics["omi/auroc_NSTEMI"] == 1
    assert np.isnan(metrics["omi/auroc_STEMI"])  # only OMI cases in this group


def test_weighted_auroc_equals_auroc_of_the_resampled_patients():
    rng = np.random.default_rng(1)
    truth, score = rng.integers(0, 2, 60), rng.integers(0, 12, 60) / 12  # with ties
    weights = np.bincount(rng.integers(60, size=60), minlength=60)
    expected = roc_auc_score(np.repeat(truth, weights), np.repeat(score, weights))
    assert _WeightedAUROC(truth, score)(weights) == pytest.approx(expected)


def test_bootstrap_separates_a_good_from_a_useless_model():
    rng = np.random.default_rng(2)
    truth = np.repeat([0, 2], 150)
    def fold(signal):
        return pd.DataFrame({"group": np.arange(300), "true_class": truth,
                             "probability_omi": signal * truth + rng.normal(size=300)})
    good, useless = {"Fold_1": fold(1.5)}, {"Fold_1": fold(0)}
    observed, replicates = bootstrap_auroc([good, useless], n_bootstrap=200, seed=0)
    assert observed[0] > 0.95 > 0.6 > observed[1]
    assert np.percentile(replicates[:, 1] - replicates[:, 0], 97.5) < 0
    identical = bootstrap_auroc([good, good], n_bootstrap=20, seed=0)[1]
    assert (identical[:, 0] == identical[:, 1]).all()
