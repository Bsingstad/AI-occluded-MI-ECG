"""Adding a second dataset to the training data, tested with simulated files in the Chongqing format."""

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
import yaml

from conftest import FS, REPOSITORY, simulate_ecg
from omi_ecg import cli
from omi_ecg.data.chongqing import ACUTE, OTHER, read_wfdb
from omi_ecg.data.ecg_files import LEADS
from omi_ecg.data.extra_training import load_extra_training
from omi_ecg.models.classifier import BACKBONES
from omi_ecg.training.cross_validation import DevelopmentData

BASH = shutil.which("bash")
if BASH and sys.platform == "win32" and "system32" in BASH.lower():
    BASH = None  # the Windows Subsystem for Linux, which cannot run this Python

# name: (positive columns, minutes to angiography, expected label; None = excluded)
PATIENTS = {"00001": ([], 9000, 0), "00002": (["UA"], 100, 1), "00003": (["STEMI", "AMI"], 100, 1),
            "00004": (["OMI", "STEMI", "AMI", "PCI"], 100, 3), "00005": (["OMI", "NSTEMI", "AMI"], 4319, 3),
            "00006": (["OMI", "STEMI", "AMI"], 4320, None), "00007": (["PCI"], 100, None),
            "00008": (["Paced"], 100, None),
            "00009": ([], 100, None), "00010": ([], 100, None), "00011": ([], 100, None), "00012": ([], 100, 0)}


def write_record(path, values, gain="1000.0(0)/mV"):
    values.astype("<i2").tofile(f"{path}.dat")
    lines = [f"{path.name} 12 500 {len(values)}", *(f"{path.name}.dat 16 {gain} 16 0 0 0 0 {lead}" for lead in LEADS)]
    path.with_suffix(".hea").write_text("\n".join(lines) + "\n")


@pytest.fixture(scope="module")
def source(tmp_path_factory):
    folder = tmp_path_factory.mktemp("chongqing")
    (folder / "CSV" / "CSV").mkdir(parents=True)
    ecg_dir = folder / "ECG_row_data" / "row_data"
    ecg_dir.mkdir(parents=True)
    rng = np.random.default_rng(5)
    rows = []
    for name, (positive, minutes, label) in PATIENTS.items():
        ecg = simulate_ecg(rng, label or 0, fs=500)
        if name == "00009":
            ecg = ecg[:3500]           # 7 seconds
        if name == "00010":
            ecg[:, 4] = 12             # lead without signal
        if name == "00011":
            ecg[100, 2] = 32_767       # impossible value
        write_record(ecg_dir / name, ecg)
        rows.append({"Patient_id": f"c{name}", "ecg_row_record": f"{name}.dat", "Time_Interval": minutes,
                     **{column: int(column in positive) for column in ["OMI", *ACUTE, *OTHER]}})
    pd.DataFrame(rows).to_csv(folder / "CSV" / "CSV" / "train.csv", index=False)
    return folder


@pytest.fixture(scope="module")
def imported(source):
    """The dataset imported through the command line, at the sampling rate of the other simulated ECGs."""
    from omi_ecg.data.chongqing import import_chongqing

    import_chongqing(source, source / "imported", fs=FS)
    return source / "imported"


def test_labels_and_exclusions(imported):
    labels = pd.read_csv(imported / "labels.csv", dtype={"jobID": str})
    expected = {f"chongqing_{name}": label for name, (_, _, label) in PATIENTS.items() if label is not None}
    assert dict(zip(labels["jobID"], labels["label"], strict=True)) == expected
    assert labels["Indikasjon"].tolist() == ["ingen", "UAP", "STEMI", "STEMI", "NSTEMI", "ingen"]
    summary = pd.read_csv(imported / "import_summary.csv").set_index("ECGs")["total"].to_dict()
    assert summary == {"included": 6, "ECG too long before angiography": 1,
                       "no acute diagnosis, but another finding": 2, "not 10 seconds long": 1,
                       "lead without signal": 1, "values above 32 mV": 1}


def test_saved_ecgs_have_the_right_order_and_unit(source, tmp_path):
    cli.main(["import-chongqing", str(source), str(tmp_path)])
    ecgs = np.load(tmp_path / "ecgs_500hz.npy")
    assert ecgs.shape == (6, 5000, 12)
    raw = np.fromfile(source / "ECG_row_data" / "row_data" / "00004.dat", dtype="<i2").reshape(-1, 12)
    np.testing.assert_allclose(ecgs[3], raw, atol=0.01)  # 1000 units per mV is the unit of the files


def test_labels_and_ecgs_in_other_folders(source, imported, tmp_path):
    ecgs, table = tmp_path / "ecgs", tmp_path / "trainCMUD.csv"
    shutil.copytree(source / "ECG_row_data" / "row_data", ecgs)
    shutil.copy(source / "CSV" / "CSV" / "train.csv", table)
    cli.main(["import-chongqing", str(ecgs), str(tmp_path / "out"), "--labels", str(table)])
    assert (tmp_path / "out" / "labels.csv").read_text() == (imported / "labels.csv").read_text()


def test_gain_and_baseline_are_used(tmp_path):
    write_record(tmp_path / "a", np.full((5000, 12), 300), gain="200(100)/mV")
    np.testing.assert_allclose(read_wfdb(tmp_path / "a"), 1.0)


def test_extra_ecgs_are_used_for_training_only(imported, small_config):
    config = small_config("ecgfounder_ordinal")
    without = DevelopmentData(config)
    config["data"]["extra_train"] = str(imported)
    with_extra = DevelopmentData(config)
    train, val = with_extra.folds["Fold_1"]

    def count(loader):
        return np.bincount(np.concatenate([classes.numpy() for _, classes in loader]), minlength=3)

    added = count(with_extra.training_loader(train, config["training"], 0)) - count(
        without.training_loader(train, config["training"], 0))
    assert added.tolist() == [2, 2, 2]
    for data in (without, with_extra):  # class weights are computed from exactly the ECGs that train the model
        loader = data.training_loader(train, config["training"], 0)
        assert np.bincount(data.training_classes(train), minlength=3).tolist() == count(loader).tolist()
    for data in (without, with_extra):
        assert len(data.validation_loader(val, config["training"]).dataset) == len(val)
    np.testing.assert_array_equal(without.classes, with_extra.classes)


def test_different_units_are_refused_without_scaling(imported, small_config):
    config = small_config("inceptiontime_binary", f"data.extra_train={imported.as_posix()}")
    study = np.random.default_rng(0).normal(0, 100, (20, 2500, 12))
    load_extra_training(config, study)
    with pytest.raises(ValueError, match="units"):
        load_extra_training(config, study / 1000)
    config["preprocessing"]["zscore"] = True
    load_extra_training(config, study / 1000)


def test_models_with_and_without_extra_data_are_compared_on_the_same_patients(imported, workspace, overrides):
    values = [*overrides("ecgfounder"), "analysis.enabled=false"]
    settings = [argument for value in values for argument in ("--set", value)]
    configs = ["configs/benchmark/ecgfounder_ordinal.yaml", "configs/ecgfounder_ordinal_chongqing.yaml"]
    cli.main(["benchmark", configs[0], "--results", "reports/chongqing", *settings])
    extra = ["--set", f"data.extra_train={imported.as_posix()}"]
    cli.main(["benchmark", configs[1], "--results", "reports/chongqing", *settings, *extra])
    cli.main(["compare", "--results", "reports/chongqing", *settings])
    cli.main(["final", configs[0], *settings])
    cli.main(["final", configs[1], *settings, *extra])
    cli.main(["compare", "--results", "reports/final", "--only", "ecgfounder_ordinal", "ecgfounder_ordinal_chongqing",
              *settings])

    for folder, n_folds in [("chongqing", 5), ("final", 1)]:
        leaderboard = pd.read_csv(workspace / "reports" / folder / "leaderboard.csv")
        assert set(leaderboard["experiment"]) == {"ecgfounder_ordinal", "ecgfounder_ordinal_chongqing"}
        assert (leaderboard["folds"] == n_folds).all()
    metrics = [json.loads((workspace / "reports" / "final" / name / "test" / "metrics.json").read_text())
               for name in ("ecgfounder_ordinal", "ecgfounder_ordinal_chongqing")]
    assert metrics[0] != metrics[1]  # the extra data had an effect

    # external validation is possible for the model without the extra data, and refused for the other one
    weights = "models/{}/final_model.pth"
    test_data = ["--test-data", str(imported)]
    cli.main(["final", configs[0], "--weights", weights.format("ecgfounder_ordinal"), *test_data, *settings])
    predictions = pd.read_csv(workspace / "reports/final/ecgfounder_ordinal_on_imported/test/predictions.csv")
    assert predictions["true_class"].tolist() == [0, 1, 1, 2, 2, 0]
    with pytest.raises(ValueError, match="training data"):
        cli.main(["final", configs[1], "--weights", weights.format("ecgfounder_ordinal_chongqing"), *test_data,
                  *settings, *extra])


@pytest.mark.skipif(BASH is None, reason="needs bash")
def test_single_lead_script_from_import_to_saved_model(source, dataset, workspace, overrides, tmp_path):
    """scripts/single_lead_chongqing.sh: import, tuning, cross-validation, final training and testing."""
    pretrained = tmp_path / "1_lead.pth"  # a small single-lead backbone in place of the published weights
    small = {"base_filters": 16, "filters": [16, 32], "blocks": [1, 1], "kernel_size": 8}
    torch.save(BACKBONES["ecgfounder"](n_leads=1, **small).state_dict(), pretrained)
    settings = [value for value in overrides("ecgfounder") if not value.startswith("model.pretrained")]
    env = {**os.environ, "PYTHON": Path(sys.executable).as_posix(), "N_TRIALS": "2",
           "DEV_LABELS": (dataset / "labels_dev.csv").as_posix(),
           "TEST_LABELS": (dataset / "labels_test.csv").as_posix(),
           "FOLDS": (dataset / "folds.json").as_posix(), "PRETRAINED": pretrained.as_posix(),
           "CHONGQING_SOURCE": source.as_posix(), "CHONGQING_LABELS": (source / "CSV/CSV/train.csv").as_posix()}
    script = (REPOSITORY / "scripts/single_lead_chongqing.sh").as_posix()
    result = subprocess.run([BASH, script, *[part for value in settings for part in ("--set", value)]],
                            cwd=workspace, env=env, capture_output=True, text=True)
    assert result.returncode == 0, result.stdout[-3000:] + result.stderr[-3000:]

    name = "ecgfounder_ordinal_1lead_chongqing"
    assert (workspace / "data/external/chongqing/labels.csv").is_file()
    assert "Extra training data from data/external/chongqing" in result.stdout
    tuned = yaml.safe_load((workspace / f"configs/tuned_1lead/{name}.yaml").read_text())
    assert tuned["preprocessing"]["leads"] == [0] and tuned["data"]["extra_train"] == "data/external/chongqing"
    for fold in range(1, 6):
        assert (workspace / f"reports/benchmark_1lead/{name}_tuned/Fold_{fold}/metrics.json").is_file()
    assert (workspace / f"reports/final/{name}_tuned/test_predictions.csv").is_file()
    state = torch.load(workspace / f"models/{name}_tuned/final_model.pth", weights_only=True)
    assert state["backbone.first_conv.conv.weight"].shape[1] == 1  # one lead
    assert not (workspace / f"configs/tuned/{name}.yaml").exists()  # apart from the 12-lead tuned configs

    # Started again with FINAL=false, next to an unfinished experiment (such as another lead): nothing is trained
    # again, the test set is not used, and the unfinished experiment only gives a warning
    results = workspace / "reports/benchmark_1lead"
    shutil.copytree(results / f"{name}_tuned/Fold_1", results / "unfinished/Fold_1")
    again = subprocess.run([BASH, script, *[part for value in settings for part in ("--set", value)]],
                           cwd=workspace, env={**env, "FINAL": "false"}, capture_output=True, text=True)
    assert again.returncode == 0, again.stdout[-3000:] + again.stderr[-3000:]
    assert again.stdout.count("already finished, skipped") == 5 and "3/3" not in again.stdout
    assert "WARNING: leaderboard of all experiments" in again.stderr
