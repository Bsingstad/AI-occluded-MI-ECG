"""Cross-validation of one experiment.

Every fold is trained for a fixed number of epochs and scored after the last one. The validation part is
never used to pick an epoch or a threshold, because that would make the score too optimistic.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from omi_ecg.data.dataset import ECGDataset, make_loader
from omi_ecg.data.ecg_files import load_ecgs
from omi_ecg.data.extra_training import load_extra_training
from omi_ecg.data.folds import read_folds
from omi_ecg.data.labels import read_labels, to_three_classes
from omi_ecg.evaluation.comparison import read_fold_metrics
from omi_ecg.evaluation.metrics import evaluate, predicted_omi
from omi_ecg.features.preprocessing import preprocess
from omi_ecg.models.classifier import build_model
from omi_ecg.models.heads import use_balanced_class_weights
from omi_ecg.training.tracking import log_figure, start_run
from omi_ecg.training.trainer import fit, get_device, predict, set_seed
from omi_ecg.visualization.performance import plot_confusion_matrix


class DevelopmentData:
    """Preprocessed development ECGs, their classes, the cross-validation folds, and any extra training ECGs."""

    def __init__(self, config):
        data, options = config["data"], dict(config["preprocessing"])
        self.labels = read_labels(data["dev_labels"])
        self.classes = to_three_classes(self.labels["label"])
        self.folds = read_folds(data["folds"], self.labels, data["group_column"])
        self.zscore = options.pop("zscore")
        raw_ecgs = load_ecgs(data, "dev", self.labels)
        self.ecgs = preprocess(raw_ecgs, data["fs"], **options)
        self.extra = load_extra_training(config, raw_ecgs)
        self.diagnosis = self.labels.get(data["diagnosis_column"])
        self.groups = patient_groups(self.labels, data["group_column"])

    def training_loader(self, rows, training, seed):
        """The given development ECGs together with all extra ECGs, in random order."""
        datasets = [ECGDataset(self.ecgs, self.classes, self.zscore, rows), self.extra]
        return make_loader(*filter(None, datasets), batch_size=training["batch_size"], shuffle=True, seed=seed,
                           num_workers=training["num_workers"])

    def training_classes(self, rows):
        """The classes of the ECGs in training_loader(rows)."""
        extra = [] if self.extra is None else [self.extra.classes]
        return np.concatenate([self.classes[rows], *extra])

    def validation_loader(self, rows, training):
        return make_loader(ECGDataset(self.ecgs, self.classes, self.zscore, rows), batch_size=training["batch_size"],
                           num_workers=training["num_workers"])


def train_fold(config, data, fold, run=None):
    """Train on one fold. Returns the validation metrics and the probabilities after the last epoch."""
    train_rows, val_rows = data.folds[fold]
    set_seed(config["seed"])
    model = build_model(config["model"], config["head"], n_leads=data.ecgs.shape[2]).to(get_device())
    class_weights = use_balanced_class_weights(model.head, data.training_classes(train_rows))
    if class_weights:
        print(f"{fold}: class weights {[round(weight, 3) for weight in class_weights]}")
    val_loader = data.validation_loader(val_rows, config["training"])
    diagnosis = None if data.diagnosis is None else data.diagnosis.iloc[val_rows]
    latest = {}

    def validate(epoch, training_values):
        latest["probabilities"] = predict(model, val_loader)
        latest["metrics"] = evaluate(data.classes[val_rows], latest["probabilities"], diagnosis)
        print(f"{fold} epoch {epoch}: loss {training_values['train/loss']:.4f}, "
              f"OMI AUROC {latest['metrics']['omi/auroc']:.4f}")
        if run:
            validation_values = {f"val/{key}": value for key, value in latest["metrics"].items()}
            run.log({"epoch": epoch, **training_values, **validation_values})

    fit(model, data.training_loader(train_rows, config["training"], config["seed"]), config["optimizer"],
        config["training"], on_epoch_end=validate)
    return latest["metrics"], latest["probabilities"]


def cross_validate(config, results_dir, overwrite=False):
    """Run all folds and save their results in results_dir/<experiment>/<fold>.

    Finished folds are skipped when they were made with the same settings, so a stopped benchmark can be
    continued. Returns one row of metrics per fold.
    """
    experiment_dir = Path(results_dir) / config["name"]
    data = None
    for fold in _fold_names(config):
        fold_dir = experiment_dir / fold
        if not overwrite and _is_finished(fold_dir, config):
            print(f"{config['name']} {fold}: already finished, skipped")
            continue
        data = data or DevelopmentData(config)
        with start_run(config, f"{config['name']}/{fold}", "fold", group=config["name"]) as run:
            metrics, probabilities = train_fold(config, data, fold, run)
            rows = data.folds[fold][1]
            log_figure(run, "val/confusion_matrix", plot_confusion_matrix(data.classes[rows], probabilities))
        save_fold(fold_dir, config, metrics,
                  prediction_table(rows, data.groups[rows], data.classes[rows], probabilities))

    fold_metrics = read_fold_metrics(experiment_dir)
    with start_run(config, f"{config['name']}/summary", "summary", group=config["name"]) as run:
        for metric in fold_metrics:
            run.summary[f"cv/{metric}_mean"] = fold_metrics[metric].mean()
            run.summary[f"cv/{metric}_sd"] = fold_metrics[metric].std()
    return fold_metrics


def _fold_names(config):
    with open(config["data"]["folds"], encoding="utf-8-sig") as file:
        return sorted(name for name in json.load(file) if name.startswith("Fold_"))


def patient_groups(labels, group_column):
    """A number per patient. Without a patient ID column, every ECG counts as its own patient."""
    return pd.factorize(labels[group_column])[0] if group_column else np.arange(len(labels))


def prediction_table(rows, groups, classes, probabilities):
    """Row numbers instead of job IDs, so the file holds no recording identifiers."""
    table = pd.DataFrame({"row": rows, "group": groups, "true_class": classes,
                          "probability_omi": probabilities[:, -1], "predicted_omi": predicted_omi(probabilities)})
    for k in range(probabilities.shape[1] - 1):
        table[f"probability_{k}"] = probabilities[:, k]
    return table


def _relevant_settings(config):
    return {key: value for key, value in config.items() if key not in ("wandb", "tuning")}


def _is_finished(fold_dir, config):
    if not (fold_dir / "metrics.json").is_file():
        return False
    saved = yaml.safe_load((fold_dir / "config.yaml").read_text(encoding="utf-8"))
    return _relevant_settings(saved) == _relevant_settings(config)


def save_fold(fold_dir, config, metrics, predictions):
    """Save the results of one fold, or of the test set, in the form that `omi-ecg compare` reads."""
    fold_dir.mkdir(parents=True, exist_ok=True)
    (fold_dir / "metrics.json").unlink(missing_ok=True)  # from an earlier run with other settings
    (fold_dir / "config.yaml").write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
    predictions.to_csv(fold_dir / "predictions.csv", index=False)
    (fold_dir / "metrics.json").write_text(json.dumps(metrics, indent=2))  # written last: marks the fold as finished
