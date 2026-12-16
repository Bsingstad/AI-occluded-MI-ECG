"""Read raw ECG files and cache them as one array per dataset split."""

from pathlib import Path

import numpy as np
import pandas as pd
from scipy import signal
from tqdm import tqdm

LEADS = ["I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6"]
DURATION_SECONDS = 10

# Number of values in a raw file -> 12 leads at 250, 500 and 1000 Hz, and the 66000-value files that
# end with a test pulse. Other lengths were excluded from the study.
ACCEPTED_FILE_SIZES = [30_000, 60_000, 66_000, 120_000]
TEST_PULSE_FILE_SIZE = 66_000


def read_ecg(path):
    """Read one raw CSV as an array of shape (samples, 12)."""
    values = np.loadtxt(path, delimiter=",", dtype="int16")
    if values.shape[0] == 65_000:  # these files have a 13th channel that is not an ECG lead
        return values.reshape(-1, 13)[:, :12]
    return values.reshape(-1, 12)


def cache_path(data_config, split):
    """Location of the cached ECG array for split "dev" or "test"."""
    name = {"dev": "train_ecgs_all", "test": "test_ecgs"}[split]
    return Path(data_config["processed_dir"]) / f"{name}_{data_config['fs']}hz.npy"


def build_ecg_cache(ecg_dir, job_ids, fs, path):
    """Read the raw CSV files of `job_ids` and save them as one array."""
    save_ecgs((read_ecg(Path(ecg_dir) / f"{job_id}.csv") for job_id in job_ids), len(job_ids), fs, path)


def save_ecgs(ecgs, n_ecgs, fs, path):
    """Resample every 10-second ECG to `fs` and save them as one float32 array (ECGs, samples, leads)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_suffix(".partial")
    n_samples = fs * DURATION_SECONDS
    array = np.lib.format.open_memmap(partial, mode="w+", dtype="float32", shape=(int(n_ecgs), n_samples, 12))
    for row, ecg in enumerate(tqdm(ecgs, total=n_ecgs, desc=f"Saving {path.name}")):
        array[row] = signal.resample(ecg, n_samples, axis=0)
    array.flush()
    del array  # close the file before renaming it; an interrupted run never leaves a half-filled cache
    partial.replace(path)


def load_ecgs(data_config, split, labels):
    """Load the ECGs that belong to the rows of `labels`, building the cache on first use."""
    path = cache_path(data_config, split)
    if not path.is_file():
        build_ecg_cache(data_config["ecg_dir"], labels["jobID"], data_config["fs"], path)
    ecgs = np.load(path, mmap_mode="r")
    if len(ecgs) != len(labels):
        raise ValueError(f"{path} has {len(ecgs)} ECGs but the label file has {len(labels)} rows. "
                         "The cache belongs to another label file: delete it and run again.")
    return ecgs


def scan_ecg_files(ecg_dir, job_ids):
    """Check which ECG files can be included: file exists, accepted length, and not only zeros."""
    rows = []
    for job_id in tqdm(job_ids, desc="Scanning ECG files"):
        path = Path(ecg_dir) / f"{job_id}.csv"
        values = np.loadtxt(path, delimiter=",") if path.is_file() else np.array([])
        rows.append({"jobID": job_id, "found": path.is_file(), "n_values": values.size,
                     "has_test_pulse": values.size == TEST_PULSE_FILE_SIZE,
                     "include": values.size in ACCEPTED_FILE_SIZES and bool(np.any(values))})
    return pd.DataFrame(rows)
