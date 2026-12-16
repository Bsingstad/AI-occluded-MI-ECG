"""Label definitions shared by every model.

The label file holds one row per ECG with a `label` from 0 to 3:

    0 control   1 current routines   2 urgent evaluation   3 emergent reperfusion (OMI)

Classes 1 and 2 are merged, so all models are trained and scored on the same three classes. A binary
model uses the same labels and only separates OMI from the rest.
"""

import numpy as np
import pandas as pd

CLASS_NAMES = ["Controls", "Current routines / Urgent evaluation", "Emergent reperfusion"]
N_CLASSES = len(CLASS_NAMES)
OMI_CLASS = 2

# Values of the diagnosis column ("Indikasjon")
CONTROL_DIAGNOSIS = "INGEN"
SUBGROUPS = {"STEMI": ["STEMI"], "NSTEMI": ["NSTEMI", "UAP"]}


def read_labels(path):
    """Read a label CSV. Job IDs are kept as text because they also are ECG file names."""
    labels = pd.read_csv(path, dtype={"jobID": str})
    missing = {"jobID", "label"} - set(labels.columns)
    if missing:
        raise ValueError(f"{path} lacks the columns {sorted(missing)}")
    return labels


def to_three_classes(raw_labels):
    """Map the original labels 0, 1, 2, 3 to the classes 0, 1, 1, 2."""
    raw = np.asarray(raw_labels)
    if not np.isin(raw, [0, 1, 2, 3]).all():
        raise ValueError(f"Labels must be 0, 1, 2 or 3, found {pd.unique(raw)}")
    raw = raw.astype(int)
    return np.where(raw > 1, raw - 1, raw)


def diagnosis_mask(diagnosis, values):
    """True where the diagnosis is one of `values` (upper case). Comparison ignores case."""
    return pd.Series(diagnosis).astype(str).str.upper().isin(values).to_numpy()
