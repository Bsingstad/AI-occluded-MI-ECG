"""ECGs from another hospital that are added to the training data.

Set `data.extra_train` in the config to a folder with two files:

    labels.csv        columns jobID and label (0-3), one row per ECG
    ecgs_500hz.npy    array (ECGs, 5000 samples, 12 leads) in the order of labels.csv

`omi-ecg import-chongqing` makes such a folder. The ECGs are only used for training. The validation folds and the
test set never change, so models with and without the extra data are scored on exactly the same patients.
"""

from pathlib import Path

import numpy as np

from omi_ecg.data.dataset import ECGDataset
from omi_ecg.data.labels import read_labels, to_three_classes
from omi_ecg.features.preprocessing import preprocess


def load_extra_training(config, study_ecgs):
    """The extra training ECGs as a dataset, preprocessed like the study ECGs. None if there are none."""
    folder, fs = config["data"]["extra_train"], config["data"]["fs"]
    if folder is None:
        return None
    labels, ecgs = load_imported(folder, fs)
    options = dict(config["preprocessing"])
    zscore = options.pop("zscore")
    if not (zscore or options["minmax"] or options["zscore_leads"]):
        _check_same_unit(study_ecgs, ecgs)
    classes = to_three_classes(labels["label"])
    print(f"Extra training data from {folder}: {np.bincount(classes, minlength=3).tolist()} ECGs in class 0, 1 and 2")
    return ECGDataset(preprocess(ecgs, fs, **options), classes, zscore)


def load_imported(folder, fs):
    """Labels and ECGs of an imported dataset."""
    labels = read_labels(Path(folder) / "labels.csv")
    path = Path(folder) / f"ecgs_{fs}hz.npy"
    ecgs = np.load(path, mmap_mode="r")
    if len(ecgs) != len(labels):
        raise ValueError(f"{path} has {len(ecgs)} ECGs but labels.csv has {len(labels)} rows. Import the data again.")
    return labels, ecgs


def typical_amplitude(ecgs, n_ecgs=500):
    """Median standard deviation of a lead, from ECGs spread over the whole array."""
    rows = np.unique(np.linspace(0, len(ecgs) - 1, n_ecgs).astype(int))
    return float(np.median([np.nanstd(ecgs[row], axis=0) for row in rows]))


def _check_same_unit(study_ecgs, extra_ecgs):
    """Without scaling, a model would learn the hospital from a difference in unit (such as mV and uV)."""
    study, extra = typical_amplitude(study_ecgs), typical_amplitude(extra_ecgs)
    print(f"Typical amplitude (median SD of a lead): study {study:.3g}, extra training data {extra:.3g}")
    if not 0.5 < extra / study < 2:
        raise ValueError(f"The extra ECGs are {extra / study:.2g} times as large as the study ECGs, so the units "
                         "probably differ. Import them again with another --units-per-mv, or use a scaling step.")
