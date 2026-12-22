import numpy as np
import pandas as pd
import pytest

from conftest import simulate_ecg
from omi_ecg.features.median_beats import PRE, WIN, extract_median_beats, load_normalised_median_beats
from omi_ecg.visualization.subtyping import plot_controls_and_missed, run_subtyping

FS = 500


@pytest.fixture(scope="module")
def recordings():
    """20 controls followed by 48 NSTEMI patients with OMI, half of them with a raised ST segment."""
    rng = np.random.default_rng(3)
    st_raised = [0] * 20 + [3, 0] * 24
    ecgs = np.stack([simulate_ecg(rng, label, FS) for label in st_raised]).astype("float32")
    return ecgs, np.repeat([0, 2], [20, 48]), np.repeat(["ingen", "NSTEMI"], [20, 48])


def test_median_beats_show_the_raised_st_segment(recordings):
    beats, info = extract_median_beats(recordings[0], FS)
    assert beats.shape == (68, 12, WIN) and len(info) == 68
    assert not np.isnan(beats).any()
    st_segment = beats[:, 1, PRE + 60:PRE + 80].mean(axis=1)  # lead II, 120-160 ms after the R peak
    assert np.median(st_segment[20::2]) > 150
    assert abs(np.median(st_segment[21::2])) < 50


def test_beats_with_a_time_scale_need_500_hz(recordings):
    with pytest.raises(ValueError, match="500 Hz"):
        extract_median_beats(recordings[0], 250)


def test_normalised_beats_are_cached(recordings, tmp_path):
    path = tmp_path / "beats.npy"
    beats = load_normalised_median_beats(path, recordings[0], FS)
    assert path.is_file() and len(beats) == len(recordings[0])
    np.testing.assert_array_equal(beats, load_normalised_median_beats(path, recordings[0], FS))
    baseline = np.median(beats[:, :, :15], axis=2)  # before the P wave
    assert np.quantile(np.abs(baseline), 0.95) < 50


@pytest.mark.parametrize("timed", [False, True])
def test_subtyping_figures(recordings, tmp_path, timed):
    ecgs, classes, diagnosis = recordings
    rng = np.random.default_rng(0)
    beats, info = (extract_median_beats(ecgs, FS) if timed else
                   (load_normalised_median_beats(tmp_path / "beats.npy", ecgs, FS), None))
    predicted = np.where(classes == 2, rng.choice([0, 1, 2], len(classes), p=[0.2, 0.2, 0.6]), 0)
    labels = pd.DataFrame({"jobID": np.arange(len(classes)).astype(str), "age": rng.normal(65, 10, len(classes))})
    assert plot_controls_and_missed(classes, predicted, diagnosis, beats, tmp_path, FS).is_file()
    figures = run_subtyping("NSTEMI", labels, classes, predicted, rng.uniform(size=len(classes)), diagnosis, beats,
                            rng.normal(size=(len(classes), 2)), tmp_path, FS, info)
    assert len(figures) >= 4
    assert all(path.is_file() for path in figures.values())
