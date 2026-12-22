"""Convert the open ECG dataset of Chongqing Medical University to the format used in this project.

Du et al., Scientific Data 2026;13:1009, https://doi.org/10.1038/s41597-026-07278-0
Data (CC0): https://doi.org/10.6084/m9.figshare.29925314

The dataset has 12-lead ECGs in WFDB format and a table with one column per diagnosis. All patients had coronary
angiography, at most seven days after the ECG. The labels of this project are approximated as follows:

    3 emergent reperfusion   OMI = 1: acute occlusion with TIMI flow 0 or 1 in the culprit vessel before PCI
    1 acute, no OMI          STEMI, NSTEMI, AMI or UA = 1, and OMI = 0 (so also a culprit vessel with TIMI flow 2)
    0 control                none of the columns is positive. These patients also had a reason for angiography, so
                             they are not healthy controls
    excluded                 no acute diagnosis, but another positive column: PCI, CTO, an occluded vessel, pacemaker,
                             earlier PCI, or ventricular arrhythmia

Labels 1 and 2 of this project become the same class in training, so label 2 is not used.

ECGs of patients with an acute diagnosis are excluded when they were recorded 72 hours or more before angiography.
Time_Interval is the number of minutes from the ECG to angiography.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from tqdm import tqdm

from omi_ecg.data.ecg_files import DURATION_SECONDS, LEADS, save_ecgs

ACUTE = ["STEMI", "NSTEMI", "AMI", "UA"]
OTHER = ["CTO", "PCI", "LM", "PLAD", "MLAD", "DLAD", "DB", "PLCX", "MLCX", "DLCX", "OM", "PRCA", "MRCA", "DRCA",
         "VF_VT", "Paced", "Prior_PCI"]
HIGHEST_PLAUSIBLE_VALUE = 32_000  # 32 mV; the files can hold values up to 32767


def import_chongqing(source, out_dir, labels_file=None, fs=500, max_minutes=72 * 60, units_per_mv=1000):
    """Write labels.csv, ecgs_<fs>hz.npy and import_summary.csv to `out_dir`.

    source: the dataset folder. The .hea and .dat files can be in any folder inside it.
    labels_file: the table with labels, default CSV/CSV/train.csv in the dataset folder. (test.csv has no labels.)
    units_per_mv: unit of the saved ECGs; 1000 gives microvolts. It only matters for models without a scaling step.
    """
    source, out_dir = Path(source), Path(out_dir)
    table = pd.read_csv(labels_file or source / "CSV" / "CSV" / "train.csv", dtype={"ecg_row_record": str})
    ecg_dir = _find_ecg_dir(source)
    records = table["ecg_row_record"].str.removesuffix(".dat")
    labels, reasons = map_labels(table, max_minutes)
    for row in tqdm(table.index[reasons == ""], desc="Checking ECG files"):
        reasons[row] = find_problem(ecg_dir / records[row])

    keep = reasons == ""
    out_dir.mkdir(parents=True, exist_ok=True)
    imported = pd.DataFrame({"jobID": "chongqing_" + records, "label": labels, "patient": table["Patient_id"],
                             "Indikasjon": _diagnosis(table)})[keep]
    save_ecgs((read_wfdb(ecg_dir / record) * units_per_mv for record in records[keep]), keep.sum(), fs,
              out_dir / f"ecgs_{fs}hz.npy")
    imported.to_csv(out_dir / "labels.csv", index=False)
    summary = _summarise(labels, reasons)
    summary.to_csv(out_dir / "import_summary.csv", index=False)
    print(summary.to_string(index=False))
    return imported


def map_labels(table, max_minutes):
    """Returns the label (0, 1 or 3) and the reason for exclusion ("" = included) of every row."""
    omi, acute = table["OMI"] > 0, (table[["OMI", *ACUTE]] > 0).any(axis=1)
    labels = pd.Series(np.select([omi, acute], [3, 1], default=0), index=table.index)
    reasons = pd.Series("", index=table.index)
    reasons[~acute & (table[OTHER] > 0).any(axis=1)] = "no acute diagnosis, but another finding"
    reasons[acute & (table["Time_Interval"] >= max_minutes)] = "ECG too long before angiography"
    return labels, reasons


def _find_ecg_dir(source):
    header = next(source.rglob("*.hea"), None)
    if header is None:
        raise FileNotFoundError(f"No .hea files in {source.resolve()} or its subfolders")
    return header.parent


def read_wfdb(path):
    """Read one WFDB record in format 16 as an array (samples, 12) in mV. `path` has no extension."""
    header = [line.split() for line in Path(f"{path}.hea").read_text().splitlines() if line.strip()]
    if not header or len(header[0]) < 3:
        raise ValueError(f"{path}: invalid WFDB header")
    n_leads, fs = int(header[0][1]), float(header[0][2])
    channels = header[1:n_leads + 1]
    names = [channel[-1].casefold() for channel in channels if len(channel) >= 3]
    expected_names = [lead.casefold() for lead in LEADS]
    if (n_leads != len(LEADS) or len(channels) != len(LEADS) or fs != 500 or
            sorted(names) != sorted(expected_names) or any(len(channel) < 3 for channel in channels) or
            {channel[1] for channel in channels} != {"16"}):
        raise ValueError(f"{path}: expected the 12 standard leads at 500 Hz in format 16")
    gains, baselines = zip(*(_gain_and_baseline(channel[2]) for channel in channels), strict=True)
    values = (_raw_values(path, n_leads) - np.array(baselines)) / np.array(gains)
    return values[:, [names.index(lead.casefold()) for lead in LEADS]]


def find_problem(path):
    """Reason to exclude the recording, or "" when it can be used."""
    if not (Path(f"{path}.dat").is_file() and Path(f"{path}.hea").is_file()):
        return "file not found"
    values = _raw_values(path, len(LEADS))
    if len(values) != 500 * DURATION_SECONDS:
        return "not 10 seconds long"
    if (np.ptp(values, axis=0) == 0).any():
        return "lead without signal"
    if np.abs(values.astype(int)).max() >= HIGHEST_PLAUSIBLE_VALUE:
        return "values above 32 mV"
    return ""


def _raw_values(path, n_leads):
    values = np.fromfile(f"{path}.dat", dtype="<i2")
    return values[:len(values) // n_leads * n_leads].reshape(-1, n_leads)


def _gain_and_baseline(text):
    """Split a WFDB gain such as "1000.0(0)/mV"."""
    gain, _, baseline = text.removesuffix("/mV").partition("(")
    return float(gain), float(baseline.rstrip(")") or 0)


def _diagnosis(table):
    """The same names as in the study: STEMI, NSTEMI, UAP or ingen (none)."""
    return np.select([table["STEMI"] > 0, (table["NSTEMI"] > 0) | (table["AMI"] > 0), table["UA"] > 0],
                     ["STEMI", "NSTEMI", "UAP"], default="ingen")


def _summarise(labels, reasons):
    """Number of ECGs per label, and per reason for exclusion."""
    names = labels.map({0: "no acute diagnosis", 1: "acute, no OMI", 3: "OMI"})
    result = reasons.where(reasons != "", "included")
    counts = pd.crosstab(result, names).reindex(columns=["no acute diagnosis", "acute, no OMI", "OMI"], fill_value=0)
    counts = counts.sort_index(key=lambda index: index != "included")
    return counts.assign(total=counts.sum(axis=1)).rename_axis(index="ECGs", columns=None).reset_index()
