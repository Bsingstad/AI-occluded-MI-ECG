"""Plot ECG recordings."""

from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.figure import Figure

from omi_ecg.data.ecg_files import DURATION_SECONDS, LEADS, read_ecg
from omi_ecg.data.labels import CLASS_NAMES, OMI_CLASS


def plot_ecg(ecg, title=""):
    """Plot one ECG of shape (samples, 12), one row per lead."""
    seconds = np.linspace(0, DURATION_SECONDS, len(ecg), endpoint=False)
    figure = Figure(figsize=(10, 15), layout="constrained")
    for axes, lead, values in zip(figure.subplots(len(LEADS), 1, sharex=True), LEADS, ecg.T, strict=True):
        axes.plot(seconds, values, lw=0.8, color="black")
        axes.set_ylabel(lead, rotation=0, ha="right")
        axes.grid(True, lw=0.4)
    axes.set_xlabel("Time (s)")
    figure.suptitle(title)
    return figure


def plot_misclassified(predictions_csv, ecg_dir, out_dir):
    """Save a plot of every missed OMI and every false alarm, in one folder per type of error.

    predictions_csv is the test_predictions.csv written by `omi-ecg final`. File names contain job IDs, so
    keep the output folder private.
    """
    table = pd.read_csv(predictions_csv, dtype={"jobID": str})
    omi = table["true_class"] == OMI_CLASS
    errors = {"missed_omi": table[omi & ~table["predicted_omi"]]}
    for k, name in enumerate(CLASS_NAMES[:OMI_CLASS]):
        folder = "false_alarm_" + name.lower().replace(" / ", "_").replace(" ", "_")
        errors[folder] = table[(table["true_class"] == k) & table["predicted_omi"]]
    for folder, rows in errors.items():
        target = Path(out_dir) / folder
        target.mkdir(parents=True, exist_ok=True)
        for job_id in rows["jobID"]:
            plot_ecg(read_ecg(Path(ecg_dir) / f"{job_id}.csv")).savefig(target / f"{job_id}.png")
        print(f"{folder}: {len(rows)} ECGs")
