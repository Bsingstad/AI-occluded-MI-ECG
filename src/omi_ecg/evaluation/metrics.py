"""Metrics that are computed in the same way for every model."""

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score

from omi_ecg.data.labels import CONTROL_DIAGNOSIS, N_CLASSES, OMI_CLASS, SUBGROUPS, diagnosis_mask


def auroc(truth, score):
    """AUROC, or NaN when only one class is present."""
    return float(roc_auc_score(truth, score)) if 0 < np.sum(truth) < len(truth) else float("nan")


def auprc(truth, score):
    """Average precision, or NaN when only one class is present."""
    return float(average_precision_score(truth, score)) if 0 < np.sum(truth) < len(truth) else float("nan")


def predicted_omi(probabilities):
    """OMI is predicted when it is the most likely class (for a binary model: probability above 0.5)."""
    return probabilities.argmax(axis=1) == probabilities.shape[1] - 1


def evaluate(classes, probabilities, diagnosis=None):
    """Metrics for one set of predictions.

    classes: true classes 0-2. probabilities: one column per class, P(OMI) last (a binary model has two
    columns). diagnosis: optional diagnosis per ECG, used for the STEMI and NSTEMI subgroups.
    """
    omi = classes == OMI_CLASS
    score = probabilities[:, -1]
    metrics = {"omi/auroc": auroc(omi, score), "omi/auprc": auprc(omi, score),
               "omi/brier": float(np.mean((score - omi) ** 2)), **_at_decision(omi, predicted_omi(probabilities))}
    acute = classes > 0  # leaves out the controls, which may have been defined by a test such as troponin
    metrics["omi/auroc_vs_acute"] = auroc(omi[acute], score[acute])

    if diagnosis is not None:
        controls = diagnosis_mask(diagnosis, [CONTROL_DIAGNOSIS])
        for group, values in SUBGROUPS.items():
            in_group = diagnosis_mask(diagnosis, values)
            metrics[f"omi/auroc_{group}"] = auroc(omi[in_group], score[in_group])
            with_controls = in_group | controls
            metrics[f"omi/auroc_{group}_and_controls"] = auroc(omi[with_controls], score[with_controls])

    if probabilities.shape[1] == N_CLASSES:
        for k in range(N_CLASSES):
            metrics[f"class_{k}/auroc"] = auroc(classes == k, probabilities[:, k])
            metrics[f"class_{k}/auprc"] = auprc(classes == k, probabilities[:, k])
        metrics["macro_auroc"] = float(np.mean([metrics[f"class_{k}/auroc"] for k in range(N_CLASSES)]))
    return metrics


def _at_decision(truth, predicted):
    def rate(hits, total):
        return float(hits.sum() / total.sum()) if total.sum() else float("nan")

    return {"omi/sensitivity": rate(truth & predicted, truth), "omi/specificity": rate(~truth & ~predicted, ~truth),
            "omi/ppv": rate(truth & predicted, predicted), "omi/npv": rate(~truth & ~predicted, ~predicted)}
