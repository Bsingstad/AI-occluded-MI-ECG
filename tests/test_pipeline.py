"""End-to-end tests on simulated ECGs with small models."""

import sys

import numpy as np
import pandas as pd
import pytest
import yaml

from omi_ecg import cli
from omi_ecg.training.cross_validation import DevelopmentData, cross_validate, train_fold
from omi_ecg.training.final import train_final
from omi_ecg.training.trainer import TrainingDiverged
from omi_ecg.training.tuning import tune

EXPERIMENTS = [f"{backbone}_{head}" for backbone in ("ecgfounder", "inceptiontime")
               for head in ("binary", "categorical", "ordinal")]


def test_benchmark_of_all_six_combinations(workspace, overrides, small_config):
    for experiment in EXPERIMENTS:
        cross_validate(small_config(experiment), "reports/benchmark")
    base = [argument for value in overrides() for argument in ("--set", value)]
    cli.main(["compare", *base])

    leaderboard = pd.read_csv("reports/benchmark/leaderboard.csv")
    assert set(leaderboard["experiment"]) == set(EXPERIMENTS)
    assert (leaderboard["folds"] == 5).all()
    assert leaderboard["auroc"].is_monotonic_decreasing
    assert leaderboard["auroc"].between(leaderboard["ci_low"], leaderboard["ci_high"]).all()
    assert (workspace / "reports/benchmark/leaderboard.png").is_file()

    predictions = pd.read_csv("reports/benchmark/ecgfounder_ordinal/Fold_1/predictions.csv")
    assert predictions["row"].tolist() == list(range(8))
    assert not predictions.astype(str).apply(lambda column: column.str.contains("dev")).any(axis=None)  # no job IDs


def test_finished_folds_are_skipped_until_the_settings_change(small_config, capsys):
    config = small_config("inceptiontime_binary")
    first = cross_validate(config, "results")
    capsys.readouterr()
    again = cross_validate(config, "results")
    assert capsys.readouterr().out.count("skipped") == 5
    pd.testing.assert_frame_equal(first, again)
    cross_validate(small_config("inceptiontime_binary", "seed=1"), "results")
    assert "skipped" not in capsys.readouterr().out


def test_same_seed_gives_the_same_result(small_config):
    config = small_config("ecgfounder_categorical")
    pd.testing.assert_frame_equal(cross_validate(config, "a"), cross_validate(config, "b"))


def test_balanced_class_weights_come_from_the_training_part_of_the_fold(small_config, capsys):
    config = small_config("inceptiontime_categorical_weighted_ce", "training.stages.0.epochs=1")
    data = DevelopmentData(config)

    def balanced(rows):
        return [round(float(len(rows) / (3 * count)), 3) for count in np.bincount(data.classes[rows], minlength=3)]

    # Most OMI ECGs in validation, so the classes of the training part differ from those of all ECGs
    val_rows = np.concatenate([np.flatnonzero(data.classes == 2)[:6], np.flatnonzero(data.classes == 0)[:2]])
    train_rows = np.setdiff1d(np.arange(len(data.classes)), val_rows)
    data.folds["Fold_1"] = (train_rows, val_rows)
    expected = balanced(train_rows)
    assert expected != balanced(np.arange(len(data.classes)))
    metrics, _ = train_fold(config, data, "Fold_1")
    assert f"Fold_1: class weights {expected}" in capsys.readouterr().out
    assert np.isfinite(metrics["omi/auroc"])
    assert config["head"]["class_weights"] == "balanced"  # the config itself is not changed
    train_final({**config, "analysis": {"enabled": False}})  # the final model: weights from all development ECGs
    assert f"Class weights {balanced(np.arange(len(data.classes)))}" in capsys.readouterr().out


def test_divergence_is_reported(small_config):
    with pytest.raises(TrainingDiverged, match="optimizer.lr"):
        cross_validate(small_config("ecgfounder_ordinal", "head.gamma=.nan"), "results")


def test_continued_tuning_tries_new_settings_and_repeats_failed_trials(small_config, monkeypatch, capsys):
    """A stopped search that is started again must not repeat the settings of its first trials."""
    from omi_ecg.training import tuning as tuning_module

    tried, crash = [], {"next": False}

    def train_fold(config, data, fold, run):  # a quick stand-in for training
        if crash["next"]:
            crash["next"] = False
            raise RuntimeError("CUDA out of memory")
        tried.append(config["optimizer"]["lr"])
        return {"omi/auroc": config["optimizer"]["lr"]}, None

    monkeypatch.setattr(tuning_module, "DevelopmentData", lambda config: type("Data", (), {"folds": {"Fold_5": 0}}))
    monkeypatch.setattr(tuning_module, "train_fold", train_fold)
    config = small_config("ecgfounder_binary", "tuning.n_trials=3")
    tune(config)
    config["tuning"]["n_trials"] = 6
    crash["next"] = True
    with pytest.raises(RuntimeError):
        tune(config)  # the first new trial stops with an error
    capsys.readouterr()
    tune(config)
    assert "1 earlier trial(s) of ecgfounder_binary stopped with an error" in capsys.readouterr().out
    assert len(tried) == 6  # the failed trial is run again
    assert tried[3:] != tried[:3]


def test_tuning_writes_a_config_that_can_be_benchmarked(workspace, overrides, small_config):
    config = small_config("ecgfounder_binary", "tuning.n_trials=2")
    path = tune(config)
    assert tune(config) == path  # continues the finished study without new trials
    tuned = yaml.safe_load(path.read_text())
    assert tuned["name"] == "ecgfounder_binary_tuned" and "data" not in tuned
    base = [argument for value in overrides() for argument in ("--set", value)]
    cli.main(["benchmark", str(path), "--results", "tuned", *base])
    assert (workspace / "tuned/leaderboard.csv").is_file()


def test_final_training_evaluation_and_figures(workspace, small_config, monkeypatch):
    monkeypatch.setitem(sys.modules, "tensorflow", None)  # UMAP imports TensorFlow if it is installed
    config = small_config("ecgfounder_ordinal", "training.stages.3.epochs=6")
    metrics = train_final(config)
    reloaded = train_final({**config, "analysis": {"enabled": False}}, "models/ecgfounder_ordinal/final_model.pth")
    np.testing.assert_allclose(list(metrics.values()), list(reloaded.values()), atol=1e-6)
    assert len(pd.read_csv("reports/final/ecgfounder_ordinal/test_predictions.csv")) == 32
    assert (workspace / "reports/final/ecgfounder_ordinal/figures/umap_test.png").is_file()


def test_plot_errors(workspace, dataset):
    labels = pd.read_csv(dataset / "labels_test.csv").assign(true_class=2, predicted_omi=False, probability_omi=0.1)
    labels.head(2).to_csv("predictions.csv", index=False)
    cli.main(["plot-errors", "predictions.csv", str(dataset / "ecgs"), "errors"])
    assert len(list((workspace / "errors").rglob("*.png"))) == 2
