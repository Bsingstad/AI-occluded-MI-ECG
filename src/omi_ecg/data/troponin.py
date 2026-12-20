"""Troponin as a second input of the classifier (late fusion), and as the target of an ECG-only model.

Every ECG gets three numbers: the measured troponin (0 when missing), the troponin that an ECG-only model
predicts, and a flag that is 1 when troponin was measured. The fusion model uses the measured value when there
is one and the predicted value otherwise. Both are log(1 + ng/L), standardised with the mean and SD of the
measured development values.

The predictions come from `omi-ecg troponin`. In every fold it splits the training patients in two: a share of
the patients with a measured troponin trains the troponin model, and all other training ECGs (also the extra
training ECGs) train the classifier. Every prediction that the classifier sees therefore comes from a model that
did not train on that patient, for training, validation and test ECGs alike. The final model is split the same
way, over all development ECGs.
"""

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from omi_ecg.data.dataset import ECGDataset
from omi_ecg.data.labels import N_CLASSES, OMI_CLASS, read_labels
from omi_ecg.evaluation.metrics import auroc

PREDICTION_FILES = {"dev": "predicted_dev.csv", "test": "predicted_test.csv", "extra": "predicted_extra.csv"}
SPLIT_FILE = "training_rows.json"


def fusion_enabled(config):
    return bool(config["troponin"]["column"])


def check_fusion_settings(config):
    """Settings that cannot be combined with troponin fusion, or that need `omi-ecg troponin` instead."""
    if config["head"].get("name") == "regression":
        raise ValueError("A regression head is only for `omi-ecg troponin`")
    if fusion_enabled(config) and config["data"]["extra_train"] and not config["troponin"]["predictions"]:
        raise ValueError("The extra training ECGs have no troponin. Set troponin.predictions")


def with_input_fingerprint(config, *paths):
    """The config plus a hash of input files. Finished folds are then rerun when one of them changes."""
    digest = hashlib.sha256()
    for path in paths:
        if Path(path).is_file():
            digest.update(Path(path).read_bytes())
    return {**config, "input_sha256": digest.hexdigest()}


def split_training_rows(rows, measured, groups, share, seed):
    """Split training rows into rows for the troponin model and rows for the classifier.

    A share of the patients with a measured troponin is drawn at random. Their measured ECGs train the troponin
    model, and none of their ECGs train the classifier. All other rows train the classifier. `groups` gives the
    patient of every row; without a patient column every ECG counts as its own patient.
    Returns (troponin_rows, classifier_rows).
    """
    if not 0 < share < 1:
        raise ValueError(f"troponin.share must be between 0 and 1, not {share}")
    rows = np.asarray(rows)
    candidates = np.unique(groups[rows[measured[rows]]])
    chosen = np.random.default_rng(seed).choice(candidates, size=round(share * len(candidates)), replace=False)
    if not len(chosen):
        raise ValueError(f"troponin.share={share} leaves no patient for the troponin model ({len(candidates)} "
                         "training patients have a measured troponin)")
    in_troponin_group = np.isin(groups[rows], chosen)
    return rows[in_troponin_group & measured[rows]], rows[~in_troponin_group]


def save_split(folder, split):
    """split: {model: (troponin_rows, classifier_rows)}."""
    content = {model: {"troponin": [int(row) for row in troponin], "classifier": [int(row) for row in classifier]}
               for model, (troponin, classifier) in split.items()}
    (Path(folder) / SPLIT_FILE).write_text(json.dumps(content))


def read_classifier_rows(folder, model, train_rows, groups):
    """The rows that the classifier may train on: the patients that the troponin model `model` did not see."""
    path = Path(folder) / SPLIT_FILE
    if not path.is_file():
        raise FileNotFoundError(f"{path} not found. Run `omi-ecg troponin` again")
    split = json.loads(path.read_text()).get(model)
    if split is None:
        raise ValueError(f"{path} has no split for '{model}'. Run `omi-ecg troponin` again")
    troponin, classifier = np.asarray(split["troponin"], dtype=int), np.asarray(split["classifier"], dtype=int)
    if (np.intersect1d(groups[troponin], groups[classifier]).size
            or not set(classifier) | set(troponin) <= set(train_rows)):
        raise ValueError(f"{path} does not match the folds or patients of this config. Use the same data settings "
                         "(labels, folds, group_column) for `omi-ecg troponin` and the fusion model")
    return classifier


def with_troponin(dataset, troponin, rows=None):
    """The same ECGs with troponin inputs, optionally only `rows`."""
    return ECGDataset(dataset.ecgs, dataset.classes, dataset.zscore, dataset.rows if rows is None else rows,
                      troponin)


def extra_troponin_inputs(settings, folder, scale, model):
    """Troponin inputs for imported extra training ECGs. They have no measured troponin, only predictions."""
    if not settings["predictions"]:
        raise ValueError("The extra training ECGs have no troponin. Set troponin.predictions")
    return troponin_inputs(settings, read_labels(Path(folder) / "labels.csv"), "extra", scale, model)


def log_troponin(values):
    """log(1 + troponin), NaN where it was not measured (empty cell).

    Text such as "<5" and negative values are refused, so that you decide how to code them (for example as the
    detection limit) instead of the program treating them as not measured.
    """
    values = pd.Series(values)
    numbers = pd.to_numeric(values, errors="coerce")
    unreadable = values[numbers.isna() & values.notna() & (values.astype(str).str.strip() != "")]
    if len(unreadable) or (numbers < 0).any():
        examples = sorted(set(unreadable.astype(str)))[:5] or sorted(numbers[numbers < 0].unique())[:5]
        raise ValueError(f"The troponin column has {len(unreadable)} values that are not numbers and "
                         f"{int((numbers < 0).sum())} negative values, such as {examples}. Code them as numbers")
    return np.log1p(numbers.to_numpy(dtype=float))


def troponin_scale(dev_labels, column):
    """Mean and SD of the measured log troponin in the development data."""
    if column not in dev_labels:
        raise ValueError(f"The label file has no column '{column}' (troponin.column)")
    values = log_troponin(dev_labels[column])
    values = values[np.isfinite(values)]
    if len(values) < 2:
        raise ValueError(f"Column '{column}' has fewer than two troponin values")
    return float(values.mean()), float(values.std())


def troponin_inputs(settings, labels, split, scale, model="all"):
    """Array (ECGs, 3): measured, predicted, measured flag.

    split: "dev", "test" or "extra". model: which troponin model predicted the values: a fold name for
    cross-validation, or "all" for the final model. Extra training ECGs have no measured troponin.
    """
    if settings["column"] in labels:
        measured = log_troponin(labels[settings["column"]])
    elif split == "extra":
        measured = np.full(len(labels), np.nan)
    else:
        raise ValueError(f"The label file has no column '{settings['column']}' (troponin.column)")
    if settings["predictions"]:
        predicted = read_predictions(settings["predictions"], split, labels, model)
    else:
        if np.isnan(measured).any():
            raise ValueError("Some ECGs have no troponin. Set troponin.predictions to the folder made by "
                             "`omi-ecg troponin`")
        predicted = np.zeros(len(labels))
    mean, sd = scale
    flag = np.isfinite(measured)
    return np.stack([np.where(flag, (measured - mean) / sd, 0.0), (predicted - mean) / sd, flag],
                    axis=1).astype(np.float32)


def read_predictions(folder, split, labels, model="all"):
    """Predicted log troponin of one troponin model for every row of `labels`, matched by jobID."""
    path = Path(folder) / PREDICTION_FILES[split]
    if not path.is_file():
        raise FileNotFoundError(f"{path} not found. Run `omi-ecg troponin` first")
    table = pd.read_csv(path, dtype={"jobID": str}).drop_duplicates("jobID").set_index("jobID")
    missing = ~labels["jobID"].isin(table.index)
    if missing.any():
        raise ValueError(f"{path} has no prediction for {missing.sum()} ECGs. Was it made with this label file?")
    if model not in table:
        raise ValueError(f"{path} has no predictions of the model '{model}'. Run `omi-ecg troponin` again")
    return table.loc[labels["jobID"], model].to_numpy(dtype=float)


def describe_troponin(classes, inputs):
    """Print how much troponin alone, and whether it was measured, tells about the classes.

    If troponin was used to define a class (for example troponin-negative controls), the fusion model partly
    learns that definition. `omi/auroc_vs_acute` (OMI against acute cases without OMI) is less affected.
    """
    measured, flag = inputs[:, 0], inputs[:, 2] > 0
    rows = []
    for k in range(N_CLASSES):
        in_class = classes == k
        values = measured[in_class & flag]
        rows.append({"class": k, "ECGs": int(in_class.sum()), "measured_%": round(100 * flag[in_class].mean(), 1),
                     "median_standardised": round(float(np.median(values)), 2) if len(values) else np.nan})
    print("Troponin by class (standardised log troponin):")
    print(pd.DataFrame(rows).to_string(index=False))
    omi = classes == OMI_CLASS
    acute = classes > 0
    print(f"OMI AUROC of measured troponin alone: {auroc(omi[flag], measured[flag]):.3f} against all, "
          f"{auroc(omi[flag & acute], measured[flag & acute]):.3f} against acute cases without OMI")
    print(f"OMI AUROC of 'troponin was measured' alone: {auroc(omi, flag):.3f}")
