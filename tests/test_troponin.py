"""Late fusion with troponin, and the ECG-only troponin model, on simulated ECGs and troponin values."""

import json

import numpy as np
import pandas as pd
import pytest
import torch

from conftest import FS, simulate_ecg
from omi_ecg.config import load_config
from omi_ecg.data.troponin import log_troponin, troponin_inputs, with_input_fingerprint
from omi_ecg.evaluation.comparison import read_fold_metrics
from omi_ecg.models.classifier import TroponinFusion, build_model
from omi_ecg.training.benchmark import run_benchmark
from omi_ecg.training.cross_validation import DevelopmentData, _is_finished, save_fold
from omi_ecg.training.final import train_final
from omi_ecg.training.troponin import train_troponin_model

QUICK = ["training.stages=[{epochs: 1, unfreeze: []}, {epochs: 1, unfreeze: all}]"]


@pytest.fixture
def troponin_overrides(workspace, dataset, overrides):
    """Label files with a troponin column that rises with the class. A third of the values are missing."""
    rng = np.random.default_rng(3)
    paths = {}
    for split in ("dev", "test"):
        labels = pd.read_csv(dataset / f"labels_{split}.csv", dtype={"jobID": str})
        troponin = np.exp(rng.normal(2 + labels["label"], 0.5))
        labels["troponin_1h"] = np.where(np.arange(len(labels)) % 3 == 0, np.nan, troponin)
        paths[split] = workspace / f"labels_{split}_troponin.csv"
        labels.to_csv(paths[split], index=False)
    return [*overrides("ecgfounder"), *QUICK, f"data.dev_labels={paths['dev'].as_posix()}",
            f"data.test_labels={paths['test'].as_posix()}"]


def test_troponin_model_and_fusion_model(workspace, troponin_overrides, capsys):
    troponin_config = load_config(workspace / "configs" / "ecgfounder_troponin.yaml", troponin_overrides)
    out_dir = train_troponin_model(troponin_config)
    dev = pd.read_csv(out_dir / "predicted_dev.csv", dtype={"jobID": str})
    labels = pd.read_csv(troponin_config["data"]["dev_labels"], dtype={"jobID": str})
    assert dev["jobID"].tolist() == labels["jobID"].tolist()
    assert list(dev.columns) == ["jobID", "Fold_1", "Fold_2", "Fold_3", "Fold_4", "Fold_5", "all"]
    assert dev.drop(columns="jobID").notna().all().all()
    assert not np.allclose(dev["Fold_1"], dev["Fold_2"])  # each fold has its own troponin model
    test = pd.read_csv(out_dir / "predicted_test.csv")
    assert len(test) == 32 and test["all"].notna().all()
    split = json.loads((out_dir / "training_rows.json").read_text())
    data = DevelopmentData(troponin_config)
    measured = labels["troponin_1h"].notna().to_numpy()
    for model, train_rows in [*((fold, rows) for fold, (rows, _) in data.folds.items()), ("all", range(40))]:
        troponin_rows, classifier_rows = set(split[model]["troponin"]), set(split[model]["classifier"])
        assert troponin_rows and classifier_rows and not troponin_rows & classifier_rows
        assert troponin_rows | classifier_rows <= set(train_rows)
        assert measured[list(troponin_rows)].all()
        patients = labels["patient"].to_numpy()
        assert not set(patients[list(troponin_rows)]) & set(patients[list(classifier_rows)])
    assert "already finished" not in capsys.readouterr().out

    config = load_config(workspace / "configs" / "ecgfounder_ordinal_troponin.yaml", troponin_overrides)
    run_benchmark([config], "reports/benchmark")
    fusion_data = DevelopmentData(config)
    for fold, (train_rows, _) in fusion_data.folds.items():  # the classifier never sees the troponin model's ECGs
        used = set(fusion_data.classifier_rows[fold])
        assert used == set(split[fold]["classifier"]) and used < set(train_rows)
    metrics = read_fold_metrics(workspace / "reports" / "benchmark" / "ecgfounder_ordinal_troponin")
    assert {"omi/auroc_vs_acute", "troponin_measured/omi_auroc", "troponin_predicted/ecgs"} <= set(metrics)
    assert metrics["troponin_measured/ecgs"].sum() + metrics["troponin_predicted/ecgs"].sum() == 40
    assert "OMI AUROC of measured troponin alone" in capsys.readouterr().out

    leaderboard = pd.read_csv(workspace / "reports" / "benchmark" / "leaderboard.csv")
    assert leaderboard["auroc_vs_acute"].notna().all()
    with pytest.raises(ValueError, match="regression head"):
        train_final(troponin_config)

    test_metrics = train_final({**config, "analysis": {**config["analysis"], "enabled": False}})
    assert test_metrics["troponin_measured/ecgs"] + test_metrics["troponin_predicted/ecgs"] == 32

    train_troponin_model(troponin_config)  # a second run reuses the finished folds
    assert capsys.readouterr().out.count("already finished") == 5


def test_inputs_use_the_prediction_where_troponin_is_missing():
    labels = pd.DataFrame({"jobID": ["a", "b"], "t": [np.e - 1, np.nan]})
    settings = {"column": "t", "predictions": None}
    with pytest.raises(ValueError, match="no troponin"):
        troponin_inputs(settings, labels, "dev", (0.0, 1.0))
    fusion = TroponinFusion(1)
    inputs = torch.tensor([[1.0, 5.0, 1.0], [0.0, 5.0, 0.0]])
    same_as_measured = torch.tensor([[1.0, -9.0, 1.0], [0.0, 5.0, 0.0]])
    torch.testing.assert_close(fusion(inputs), fusion(same_as_measured))  # the prediction is ignored when measured


def test_dropout_replaces_measured_values_in_training_only():
    torch.manual_seed(0)
    fusion = TroponinFusion(1, dropout=1.0)
    inputs = torch.tensor([[1.0, 5.0, 1.0]])
    as_predicted = torch.tensor([[0.0, 5.0, 0.0]])
    torch.testing.assert_close(fusion(inputs), fusion(as_predicted))
    fusion.eval()
    assert not torch.allclose(fusion(inputs), fusion(as_predicted))


def test_fusion_model_needs_troponin_and_a_classification_head():
    model_config = {"name": "ecgfounder", "pretrained": None, "base_filters": 16, "filters": [16, 32],
                     "blocks": [1, 1], "kernel_size": 8}
    settings = {"column": "t", "predictions": None, "dropout": 0.0, "target": None}
    model = build_model(model_config, {"name": "ordinal"}, troponin=settings)
    ecgs = torch.randn(2, 12, 1000)
    assert model(ecgs, torch.zeros(2, 3)).shape == (2, 2)
    with pytest.raises(ValueError, match="needs troponin"):
        model(ecgs)
    with pytest.raises(ValueError, match="classification head"):
        build_model(model_config, {"name": "regression"}, troponin=settings)
    assert build_model(model_config, {"name": "ordinal"}).troponin is None


def test_extra_ecgs_get_predicted_troponin(workspace, troponin_overrides):
    """Extra training ECGs have no troponin: the troponin model never trains on them, and predicts them."""
    folder = workspace / "extra"
    folder.mkdir()
    rng = np.random.default_rng(4)
    labels = [0, 1, 3] * 2
    pd.DataFrame({"jobID": [f"x{i}" for i in range(6)], "label": labels}).to_csv(folder / "labels.csv", index=False)
    np.save(folder / f"ecgs_{FS}hz.npy", np.stack([simulate_ecg(rng, label) for label in labels]).astype("float32"))
    extra = [*troponin_overrides, f"data.extra_train={folder.as_posix()}"]
    out_dir = train_troponin_model(load_config(workspace / "configs" / "ecgfounder_troponin.yaml", extra))
    predicted = pd.read_csv(out_dir / "predicted_extra.csv", dtype={"jobID": str})
    assert len(predicted) == 6 and predicted.drop(columns="jobID").notna().all().all()

    config = load_config(workspace / "configs" / "ecgfounder_ordinal_troponin.yaml", extra)
    data = DevelopmentData(config)
    inputs, _ = next(iter(data.training_loader("Fold_1", {**config["training"], "batch_size": 64}, 0)))
    n_dev = len(data.classifier_rows["Fold_1"])
    assert len(inputs[1]) == n_dev + 6
    assert (inputs[1][:, 2] == 0).sum() >= 6  # the extra ECGs count as not measured
    with pytest.raises(ValueError, match="have no troponin"):
        DevelopmentData(load_config(workspace / "configs" / "ecgfounder_ordinal_troponin.yaml",
                                    [*extra, "troponin.predictions=null"]))


def test_unreadable_troponin_values_are_refused():
    assert np.isnan(log_troponin(["", None, "4"])[:2]).all()
    for values in (["<5", "3"], ["-1", "3"]):
        with pytest.raises(ValueError, match="Code them as numbers"):
            log_troponin(values)


def test_each_fold_uses_its_own_troponin_model(tmp_path):
    labels = pd.DataFrame({"jobID": ["a", "b"], "t": [np.nan, 10.0]})
    pd.DataFrame({"jobID": ["a", "b"], "Fold_1": [1.0, 2.0], "Fold_2": [3.0, 4.0], "all": [5.0, 6.0]}).to_csv(
        tmp_path / "predicted_dev.csv", index=False)
    settings = {"column": "t", "predictions": tmp_path}
    for model, expected in (("Fold_1", 1.0), ("Fold_2", 3.0), ("all", 5.0)):
        assert troponin_inputs(settings, labels, "dev", (0.0, 1.0), model)[0, 1] == expected
    with pytest.raises(ValueError, match="no predictions of the model"):
        troponin_inputs(settings, labels, "dev", (0.0, 1.0), "Fold_3")


def test_finished_folds_are_rerun_when_the_input_file_changes(tmp_path):
    inputs, fold_dir = tmp_path / "predicted_dev.csv", tmp_path / "Fold_1"
    inputs.write_text("jobID,log_troponin\na,1.0\n")
    config = {"seed": 1, "data": {}, "troponin": {"column": "t"}}
    save_fold(fold_dir, with_input_fingerprint(config, inputs), {"omi/auroc": 0.5}, pd.DataFrame({"row": [0]}))
    assert _is_finished(fold_dir, with_input_fingerprint(config, inputs))
    inputs.write_text("jobID,log_troponin\na,2.0\n")
    assert not _is_finished(fold_dir, with_input_fingerprint(config, inputs))
