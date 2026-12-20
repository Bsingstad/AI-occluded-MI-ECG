"""The ECG-only troponin model, whose predictions the fusion model uses where troponin was not measured.

In every fold the training patients are split in two (`troponin.share`). A share of the patients with a measured
troponin trains the troponin model; all other training ECGs, also the extra training ECGs, are left for the
classifier. The troponin model then predicts every development ECG and every extra training ECG. So every
prediction that the classifier sees, in training, validation and testing, comes from a model that did not train
on that patient. The final model is split the same way over all development ECGs, and its troponin model also
predicts the test ECGs.

Output in reports/troponin/<name>: predicted_dev.csv, predicted_extra.csv (jobID, one column per fold, and
"all"), predicted_test.csv (jobID, "all"), training_rows.json (the split) and the results per fold. The files
hold patient-level data: keep them out of git and other services.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.stats import pearsonr, spearmanr

from omi_ecg.data.dataset import ECGDataset, make_loader
from omi_ecg.data.labels import read_labels
from omi_ecg.data.troponin import (
    PREDICTION_FILES,
    log_troponin,
    save_split,
    split_training_rows,
    with_input_fingerprint,
)
from omi_ecg.models.classifier import build_model
from omi_ecg.training.cross_validation import DevelopmentData, _is_finished, save_fold
from omi_ecg.training.final import _load_split
from omi_ecg.training.tracking import start_run
from omi_ecg.training.trainer import fit, get_device, predict, set_seed

RESULTS_DIR = "reports/troponin"


def train_troponin_model(config, results_dir=RESULTS_DIR):
    """Train the troponin models (one per fold and one on all data) and write their predictions."""
    column = config["troponin"]["target"]
    if not column or config["head"].get("name") != "regression":
        raise ValueError("Use a config with head.name: regression and troponin.target "
                         "(see configs/ecgfounder_troponin.yaml)")
    out_dir = Path(results_dir) / config["name"]
    # New troponin values or new folds: train again
    config = with_input_fingerprint(config, config["data"]["dev_labels"], config["data"]["folds"])
    if not config["data"]["group_column"]:
        print("WARNING: data.group_column is not set, so the split is per ECG. ECGs of the same patient can then "
              "train both the troponin model and the classifier.")
    data = DevelopmentData(config)
    target = log_troponin(_column(data.labels, column)).astype(np.float32)
    measured = np.isfinite(target)
    print(f"{measured.sum()} of {len(target)} development ECGs have a value in '{column}'")

    all_dev = ECGDataset(data.ecgs, target, data.zscore)
    predictions = pd.DataFrame({"jobID": data.labels["jobID"]})
    extra_predictions = None
    if data.extra is not None:
        extra_labels = read_labels(Path(config["data"]["extra_train"]) / "labels.csv")
        extra_predictions = pd.DataFrame({"jobID": extra_labels["jobID"]})
    share, split = config["troponin"]["share"], {}
    models = [(fold, rows) for fold, (rows, _) in data.folds.items()] + [("all", np.arange(len(target)))]
    for index, (model_name, train_rows) in enumerate(models):
        split[model_name] = split_training_rows(train_rows, measured, data.groups, share, config["seed"] + index)
        troponin_rows, classifier_rows = split[model_name]
        print(f"{model_name}: the troponin model trains on {len(troponin_rows)} ECGs, the classifier on "
              f"{len(classifier_rows)} of the {len(train_rows)} development ECGs")
        fold_dir = out_dir / model_name
        finished = model_name != "all" and _is_finished(fold_dir, config)
        if finished and _saved_complete(fold_dir, len(target), extra_predictions):
            print(f"{model_name}: already finished, skipped")
            values = pd.read_csv(fold_dir / "predictions.csv").sort_values("row")["log_troponin"].to_numpy()
            extra_values = (None if extra_predictions is None
                            else pd.read_csv(fold_dir / "extra.csv")["log_troponin"].to_numpy())
        else:
            with start_run(config, f"{config['name']}/{model_name}", "troponin", group=config["name"]) as run:
                model = _train(config, data, target, troponin_rows, run)
            values = _predict(model, all_dev, config)
            extra_values = None if extra_predictions is None else _predict(model, data.extra, config)
            if model_name == "all":
                weights = Path("models") / config["name"] / "troponin_model.pth"
                weights.parent.mkdir(parents=True, exist_ok=True)
                torch.save(model.state_dict(), weights)
            else:
                val_rows = data.folds[model_name][1]
                metrics = regression_metrics(target[val_rows], values[val_rows])
                print(f"{model_name} (validation ECGs): " + ", ".join(f"{k} {v:.3f}" for k, v in metrics.items()))
                save_fold(fold_dir, config, metrics,
                          pd.DataFrame({"row": np.arange(len(values)), "log_troponin": values}))
                if extra_predictions is not None:
                    pd.DataFrame({"log_troponin": extra_values}).to_csv(fold_dir / "extra.csv", index=False)
        predictions[model_name] = values
        if extra_predictions is not None:
            extra_predictions[model_name] = extra_values
    _save(out_dir / PREDICTION_FILES["dev"], predictions)
    if extra_predictions is not None:
        _save(out_dir / PREDICTION_FILES["extra"], extra_predictions)
    else:
        (out_dir / PREDICTION_FILES["extra"]).unlink(missing_ok=True)  # from an earlier run with extra data
    save_split(out_dir, split)
    test_labels, _, test_set = _load_split(config, "test")
    test_values = _predict(model, test_set, config)
    _save(out_dir / PREDICTION_FILES["test"], pd.DataFrame({"jobID": test_labels["jobID"], "all": test_values}))
    if column in test_labels:
        test_metrics = regression_metrics(log_troponin(test_labels[column]), test_values)
        pd.DataFrame([test_metrics]).to_csv(out_dir / "test_metrics.csv", index=False)
        print("Test: " + ", ".join(f"{key} {value:.3f}" for key, value in test_metrics.items()))
    return out_dir


def regression_metrics(truth, predicted):
    """Error in log(1 + ng/L) for the ECGs that have a measured value."""
    known = np.isfinite(truth)
    truth, predicted = truth[known], predicted[known]
    if known.sum() < 3:
        return {"ecgs": int(known.sum())}
    return {"ecgs": int(known.sum()), "mae_log": float(np.mean(np.abs(truth - predicted))),
            "pearson_log": float(pearsonr(truth, predicted)[0]), "spearman": float(spearmanr(truth, predicted)[0])}


def _saved_complete(fold_dir, n_ecgs, extra_predictions):
    """A finished fold from this version: predictions for every development ECG, and for the extra ECGs."""
    complete = len(pd.read_csv(fold_dir / "predictions.csv")) == n_ecgs
    if extra_predictions is not None:
        extra = fold_dir / "extra.csv"
        complete = complete and extra.is_file() and len(pd.read_csv(extra)) == len(extra_predictions)
    return complete


def _column(labels, column):
    if column not in labels:
        raise ValueError(f"The label file has no column '{column}'")
    return labels[column]


def _train(config, data, target, rows, run):
    set_seed(config["seed"])
    training = config["training"]
    model = build_model(config["model"], config["head"], data.ecgs.shape[2]).to(get_device())
    with torch.no_grad():
        model.head.linear.bias.fill_(float(target[rows].mean()))  # start at the mean instead of 0
    loader = make_loader(ECGDataset(data.ecgs, target, data.zscore, rows), batch_size=training["batch_size"],
                         shuffle=True, seed=config["seed"], num_workers=training["num_workers"])
    fit(model, loader, config["optimizer"], training,
        on_epoch_end=lambda epoch, values: run.log({"epoch": epoch, **values}))
    return model


def _predict(model, dataset, config):
    loader = make_loader(dataset, batch_size=config["training"]["batch_size"],
                         num_workers=config["training"]["num_workers"])
    return predict(model, loader)[:, 0]


def _save(path, table):
    path.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(path, index=False)
    print(f"Saved {path}")
