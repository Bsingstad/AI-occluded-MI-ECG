"""Train the chosen model on all development data and evaluate it once on the held-out test set."""

from pathlib import Path

import numpy as np
import torch
import wandb

from omi_ecg.data.dataset import ECGDataset, make_loader
from omi_ecg.data.ecg_files import cache_path, load_ecgs
from omi_ecg.data.extra_training import load_extra_training, load_imported
from omi_ecg.data.labels import OMI_CLASS, SUBGROUPS, read_labels, to_three_classes
from omi_ecg.data.troponin import (
    check_fusion_settings,
    extra_troponin_inputs,
    fusion_enabled,
    read_classifier_rows,
    troponin_inputs,
    troponin_scale,
    with_troponin,
)
from omi_ecg.evaluation.metrics import evaluate, predicted_omi
from omi_ecg.features.median_beats import extract_median_beats, load_normalised_median_beats
from omi_ecg.features.preprocessing import preprocess
from omi_ecg.models.classifier import build_model, load_weights
from omi_ecg.training.cross_validation import patient_groups, prediction_table, save_fold, troponin_subgroups
from omi_ecg.training.tracking import log_figure, start_run
from omi_ecg.training.trainer import extract_features, fit, get_device, predict, set_seed
from omi_ecg.visualization.performance import plot_confusion_matrix, plot_feature_map
from omi_ecg.visualization.subtyping import plot_controls_and_missed, run_subtyping


def train_final(config, weights=None, test_data=None):
    """Train (or load `weights`), test, and save everything in models/<name> and reports/final/<name>.

    The test set is only used after training, so it cannot influence the model. `omi-ecg compare --results
    reports/final` compares the test results of several models.

    test_data: folder of an imported dataset that replaces the test set, for external validation of `weights`.
    """
    check_fusion_settings(config)
    name = config["name"]
    if test_data:
        _check_external_test(config, weights, test_data)
        name = f"{name}_on_{Path(test_data).name}"
    report_dir = Path("reports/final") / name
    report_dir.mkdir(parents=True, exist_ok=True)
    set_seed(config["seed"])
    training = config["training"]
    test_labels, test_ecgs, test_set = _load_split(config, "test", test_data)
    test_classes, n_leads = test_set.classes, test_set.ecgs.shape[2]
    test_loader = make_loader(test_set, batch_size=training["batch_size"], num_workers=training["num_workers"])
    model = build_model(config["model"], config["head"], n_leads, config["troponin"]).to(get_device())

    with start_run(config, name, "final") as run:
        if weights:
            load_weights(model, weights)
        else:
            dev_labels, dev_ecgs, dev_set = _load_split(config, "dev")
            extra = load_extra_training(config, dev_ecgs)
            settings = config["troponin"]
            if fusion_enabled(config) and settings["predictions"]:  # leave out the troponin model's ECGs
                groups = patient_groups(dev_labels, config["data"]["group_column"])
                rows = read_classifier_rows(settings["predictions"], "all", np.arange(len(dev_labels)), groups)
                dev_set = with_troponin(dev_set, dev_set.troponin, rows)
                if extra is not None:
                    scale = troponin_scale(dev_labels, settings["column"])
                    extra = with_troponin(extra, extra_troponin_inputs(settings, config["data"]["extra_train"],
                                                                       scale, "all"))
            datasets = filter(None, [dev_set, extra])
            train_loader = make_loader(*datasets, batch_size=training["batch_size"], shuffle=True, seed=config["seed"],
                                       num_workers=training["num_workers"])
            fit(model, train_loader, config["optimizer"], training,
                on_epoch_end=lambda epoch, values: run.log({"epoch": epoch, **values}))
            weights = Path("models") / config["name"] / "final_model.pth"
            weights.parent.mkdir(parents=True, exist_ok=True)
            torch.save(model.state_dict(), weights)
            if config["wandb"]["upload_model"]:
                artifact = wandb.Artifact(config["name"], type="model")
                artifact.add_file(str(weights))
                run.log_artifact(artifact)

        probabilities = predict(model, test_loader)
        diagnosis = test_labels.get(config["data"]["diagnosis_column"])
        metrics = evaluate(test_classes, probabilities, diagnosis)
        if test_set.troponin is not None:
            metrics.update(troponin_subgroups(test_classes, probabilities, test_set.troponin[:, 2] > 0))
        run.log({f"test/{key}": value for key, value in metrics.items()})
        log_figure(run, "test/confusion_matrix", plot_confusion_matrix(test_classes, probabilities))
        for key, value in metrics.items():
            print(f"{key:32s} {value:.4f}")
        _save_predictions(report_dir / "test_predictions.csv", test_labels, test_classes, probabilities)
        groups = patient_groups(test_labels, config["data"]["group_column"])
        save_fold(report_dir / "test", config, metrics,
                  prediction_table(np.arange(len(groups)), groups, test_classes, probabilities))

        if config["analysis"]["enabled"]:
            features = extract_features(model, test_loader)
            test_path = (Path(test_data) / f"ecgs_{config['data']['fs']}hz.npy" if test_data
                         else cache_path(config["data"], "test"))
            beats_path = test_path.with_name(f"{test_path.stem}_median.npy")
            for key, figure in _analyse(config, report_dir, test_labels, test_classes, test_ecgs, probabilities,
                                        features, diagnosis, beats_path).items():
                run.log({f"analysis/{key}": wandb.Image(str(figure))})
    return metrics


def _check_external_test(config, weights, test_data):
    if weights is None:
        raise ValueError("Give the trained weights of the model that you want to test on this dataset")
    if fusion_enabled(config):
        raise ValueError("An imported dataset has no troponin values, so a fusion model cannot be tested on it")
    extra_train = config["data"]["extra_train"]
    if extra_train and Path(extra_train).resolve() == Path(test_data).resolve():
        raise ValueError(f"{test_data} is in the training data of this model, so it cannot be used to test it")


def _load_split(config, split, folder=None):
    """Returns the labels, the raw ECGs, and a dataset with the preprocessed ECGs."""
    data, options = config["data"], dict(config["preprocessing"])
    zscore = options.pop("zscore")
    if folder:
        labels, raw_ecgs = load_imported(folder, data["fs"])
    else:
        labels = read_labels(data[f"{split}_labels"])
        raw_ecgs = load_ecgs(data, split, labels)
    troponin = None
    if fusion_enabled(config):
        settings = config["troponin"]
        scale = troponin_scale(read_labels(data["dev_labels"]), settings["column"])
        troponin = troponin_inputs(settings, labels, split, scale)
    dataset = ECGDataset(preprocess(raw_ecgs, data["fs"], **options), to_three_classes(labels["label"]), zscore,
                         troponin=troponin)
    return labels, raw_ecgs, dataset


def _save_predictions(path, labels, classes, probabilities):
    """One row per test ECG. The file holds patient-level data: keep it out of git and other services."""
    table = labels.assign(true_class=classes, predicted_omi=predicted_omi(probabilities),
                          probability_omi=probabilities[:, -1])
    for k in range(probabilities.shape[1] - 1):
        table[f"probability_{k}"] = probabilities[:, k]
    table.to_csv(path, index=False)


def _analyse(config, report_dir, labels, classes, ecgs, probabilities, features, diagnosis, beats_path):
    """Feature map and subtyping. Returns {name: figure path}."""
    from umap import UMAP  # slow to import and only needed here

    out_dir, fs = report_dir / "figures", config["data"]["fs"]
    out_dir.mkdir(exist_ok=True)
    embedding = UMAP(n_components=2, random_state=config["seed"]).fit_transform(features)
    figures = {"umap": out_dir / "umap_test.png"}
    plot_feature_map(embedding, classes, diagnosis).savefig(figures["umap"], dpi=150)
    if diagnosis is None:
        print("No diagnosis column: subtyping skipped")
        return figures

    if config["analysis"]["beats"] == "normalised":
        beats, beat_info = load_normalised_median_beats(beats_path, ecgs, fs), None
    else:
        beats, beat_info = extract_median_beats(ecgs, fs)
    predicted = np.where(predicted_omi(probabilities), OMI_CLASS, probabilities[:, :2].argmax(axis=1))
    controls_figure = plot_controls_and_missed(classes, predicted, diagnosis, beats, out_dir, fs)
    if controls_figure:
        figures["controls_vs_missed"] = controls_figure
    for group in SUBGROUPS:
        group_figures = run_subtyping(group, labels.reset_index(drop=True), classes, predicted, probabilities[:, -1],
                                      diagnosis, beats, embedding, out_dir, fs, beat_info, seed=config["seed"])
        figures.update({f"{group}/{name}": path for name, path in group_figures.items()})
    return figures
