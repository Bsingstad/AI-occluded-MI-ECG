"""Simulated ECGs and small models, so the whole pipeline can be tested without patient data or a GPU."""

import json
import shutil
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
import pytest

from omi_ecg.config import load_config

matplotlib.use("Agg")

REPOSITORY = Path(__file__).parents[1]
FS = 250
DIAGNOSES = {0: ["ingen"], 1: ["NSTEMI", "UAP"], 2: ["UAP", "NSTEMI"], 3: ["STEMI", "NSTEMI"]}

SMALL_MODELS = {
    "ecgfounder": ["model.pretrained=null", "model.base_filters=16", "model.filters=[16, 32]", "model.blocks=[1, 1]",
                   "model.kernel_size=8", "optimizer.lr=0.01"],
    "inceptiontime": ["model.depth=3", "model.n_filters=4", "model.bottleneck_size=4", "model.kernel_size=9",
                      "training.stages.0.epochs=2"],
}


def simulate_ecg(rng, label, fs=FS, seconds=10):
    """Regular beats (P wave, QRS complex, T wave) in microvolts. The ST segment is raised when label is 3.

    The leads differ a few milliseconds in timing, as in real ECGs. The search for the QRS onset needs this.
    """
    time = np.arange(fs * seconds) / fs
    heart_rate = rng.uniform(55, 90)
    beat_times = np.arange(rng.uniform(0.2, 0.6), seconds, 60 / heart_rate)
    st_level = 350 if label == 3 else 0
    lead_gain, lead_delay = rng.uniform(0.6, 1.2, size=12), rng.normal(0, 0.006, size=12)
    ecg = np.zeros((len(time), 12))
    for beat in beat_times:
        for offset, height, width in [(-0.16, 120, 0.02), (-0.025, -120, 0.008), (0, 1100, 0.010), (0.03, -220, 0.010),
                                      (0.14, st_level, 0.05), (0.28, 280, 0.04)]:
            ecg += height * lead_gain * np.exp(-((time[:, None] - beat - offset - lead_delay) ** 2) / (2 * width**2))
    return (ecg + rng.normal(0, 8, ecg.shape)).astype("int16")


def write_split(folder, name, n_ecgs, rng):
    labels = np.arange(n_ecgs) % 4
    job_ids = [f"{name}{i}" for i in range(n_ecgs)]
    for job_id, label in zip(job_ids, labels, strict=True):
        np.savetxt(folder / "ecgs" / f"{job_id}.csv", simulate_ecg(rng, label).ravel(), fmt="%d", delimiter=",")
    table = pd.DataFrame({"jobID": job_ids, "label": labels, "patient": [f"p{i}" for i in range(n_ecgs)],
                          "Indikasjon": [DIAGNOSES[label][i // 4 % len(DIAGNOSES[label])]
                                         for i, label in enumerate(labels)]})
    table.to_csv(folder / f"labels_{name}.csv", index=False)
    return table


@pytest.fixture(scope="session")
def dataset(tmp_path_factory):
    """Folder with 40 development and 32 test ECGs and five folds."""
    folder = tmp_path_factory.mktemp("dataset")
    (folder / "ecgs").mkdir()
    rng = np.random.default_rng(0)
    write_split(folder, "dev", 40, rng)
    write_split(folder, "test", 32, rng)
    blocks = np.arange(40).reshape(5, 8)
    folds = {f"Fold_{k + 1}": {"Train": np.delete(blocks, k, axis=0).ravel().tolist(), "Val": blocks[k].tolist()}
             for k in range(5)}
    (folder / "folds.json").write_text(json.dumps(folds))
    return folder


@pytest.fixture
def workspace(dataset, tmp_path, monkeypatch):
    """Empty working directory with a copy of the real config files."""
    shutil.copytree(REPOSITORY / "configs", tmp_path / "configs")
    monkeypatch.chdir(tmp_path)
    return tmp_path


@pytest.fixture
def overrides(dataset):
    """Returns the --set values that make a real config small and point it to the simulated data."""
    def build(backbone=None):
        return [f"data.dev_labels={(dataset / 'labels_dev.csv').as_posix()}",
                f"data.test_labels={(dataset / 'labels_test.csv').as_posix()}",
                f"data.ecg_dir={(dataset / 'ecgs').as_posix()}", f"data.folds={(dataset / 'folds.json').as_posix()}",
                f"data.processed_dir={(dataset / 'processed').as_posix()}", f"data.fs={FS}",
                "data.group_column=patient", "wandb.mode=disabled", "training.batch_size=8",
                *SMALL_MODELS.get(backbone, [])]
    return build


@pytest.fixture
def small_config(workspace, overrides):
    def build(experiment, *extra):
        backbone = experiment.split("_")[0]
        return load_config(workspace / "configs" / "benchmark" / f"{experiment}.yaml", [*overrides(backbone), *extra])
    return build
