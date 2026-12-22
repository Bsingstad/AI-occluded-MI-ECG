import json

import numpy as np
import pandas as pd
import pytest

from omi_ecg.data.dataset import ECGDataset, make_loader
from omi_ecg.data.ecg_files import build_ecg_cache, read_ecg, scan_ecg_files
from omi_ecg.data.folds import read_folds
from omi_ecg.data.labels import to_three_classes
from omi_ecg.features.preprocessing import minmax_scale, preprocess


def test_three_classes():
    assert to_three_classes([0, 1, 2, 3]).tolist() == [0, 1, 1, 2]
    with pytest.raises(ValueError):
        to_three_classes([0, 4])


def test_thirteenth_channel_is_dropped(tmp_path):
    values = np.arange(65_000) % 13
    np.savetxt(tmp_path / "a.csv", values, fmt="%d")
    ecg = read_ecg(tmp_path / "a.csv")
    assert ecg.shape == (5000, 12)
    assert (ecg == np.arange(12)).all()


def test_cache_resamples_and_keeps_the_order(tmp_path):
    for job_id, level in [("a", 5), ("b", 9)]:
        np.savetxt(tmp_path / f"{job_id}.csv", np.full(30_000, level), fmt="%d")
    build_ecg_cache(tmp_path, ["b", "a"], 500, tmp_path / "cache.npy")
    ecgs = np.load(tmp_path / "cache.npy")
    assert ecgs.shape == (2, 5000, 12)
    np.testing.assert_allclose(ecgs[:, 0, 0], [9, 5], rtol=1e-5)


def test_scan_finds_unusable_files(tmp_path):
    for name, values in {"good": np.ones(30_000), "zeros": np.zeros(30_000), "short": np.ones(100)}.items():
        np.savetxt(tmp_path / f"{name}.csv", values, fmt="%d")
    table = scan_ecg_files(tmp_path, ["good", "zeros", "short", "absent"]).set_index("jobID")
    assert table["include"].to_dict() == {"good": True, "zeros": False, "short": False, "absent": False}
    assert not table.loc["absent", "found"]


def test_folds_with_the_same_patient_on_both_sides_are_refused(tmp_path):
    labels = pd.DataFrame({"jobID": list("abcd"), "patient": [1, 2, 3, 1]})
    path = tmp_path / "folds.json"
    path.write_text(json.dumps({"Fold_1": {"Train": [0, 1], "Val": [2, 3]}}))
    assert list(read_folds(path, labels)) == ["Fold_1"]
    with pytest.raises(ValueError, match="patient"):
        read_folds(path, labels, "patient")


def test_preprocessing_treats_each_ecg_on_its_own():
    ecgs = np.random.default_rng(0).normal(size=(5, 1000, 12)).astype("float32")
    options = {"baseline_wander": True, "notch": True, "lowpass": True, "minmax": True}
    together = preprocess(ecgs, 500, **options, chunk_size=2)
    np.testing.assert_allclose(together[3:4], preprocess(ecgs[3:4], 500, **options), atol=1e-6)
    assert together.min() == 0 and together.max() == 1
    assert preprocess(ecgs, 500, False, False, False, False, leads=[1]).shape == (5, 1000, 1)


def test_filters_remove_drift_and_power_line_noise():
    time = np.arange(5000) / 500
    noise = np.sin(2 * np.pi * 0.1 * time) + np.sin(2 * np.pi * 50 * time)
    filtered = preprocess(np.tile(noise[None, :, None], (1, 1, 12)), 500, True, True, False, False)
    middle = filtered[0, 2000:3000]  # the 0.5 Hz filter leaves some drift near both ends of the recording
    assert np.abs(middle).max() < 0.05 * np.abs(noise).max()


def test_constant_lead_does_not_give_nan():
    assert (minmax_scale(np.full((1, 10, 12), 3.0)) == 0).all()


def test_loader_order_depends_only_on_the_seed():
    ecgs, classes = np.zeros((20, 10, 12), dtype="float32"), np.arange(20)
    def order(seed):
        loader = make_loader(ECGDataset(ecgs, classes, False), batch_size=4, shuffle=True, seed=seed)
        return [c for _, batch in loader for c in batch.tolist()]
    assert order(1) == order(1) != order(2)
