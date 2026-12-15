"""Plot the median beats of a series of 12-lead ECGs on top of each other, to follow the development over time.

Each job ID is one ECG csv in ECG_PATH (same format as plot_ecgs.py). For every ECG one median beat per
lead is computed, and the 12 leads are drawn in the standard 3x4 layout with all ECGs overlaid, colour
coded from first (dark) to last (yellow), with a legend giving the recording time of each ECG.

Median beats:
  1. 1000 Hz recordings are resampled to 500 Hz so all ECGs share the same time grid;
  2. the ECG is preprocessed with the same functions as coral_ordinal_inference_3class.py
     (src.data.ecg.augmentation), switched on/off in PREPROCESS below;
  3. R peaks are found with nk.ecg_findpeaks on lead II cleaned with nk.ecg_clean (used for peak
     detection only; the beats themselves are cut from the step-2 signal);
  4. each lead is cut into a FIXED window around every R peak (PRE s before to POST s after) and the
     sample-wise median is taken. The window is fixed in seconds (not heart-rate dependent), so the
     time axis is the same for every ECG and intervals can be compared directly between them;
  5. each lead is shifted so that the PR segment (flattest stretch just before the QRS) is at zero,
     so ST deviation is measured from the isoelectric line (set REBASELINE = False to skip).

Usage: edit JOB_IDS / OUT_PATH below, then run from the repo root (so `src` is importable):
    python plot_median_series.py
"""

import os
from datetime import datetime

import matplotlib.pyplot as plt
import neurokit2 as nk
import numpy as np
from scipy import signal

from src.data.ecg.augmentation import (
    minmax_scale_pr_patient_pr_lead,
    remove_baseline_wander,
    notch_filter,
    lowpass_filter,
)

ECG_PATH = "../../../data/ahus_ecg/dataset_JR/"
# ECGs to compare, in the order they should be coloured (first = dark, last = yellow)
JOB_IDS = [
    "20230513-123123.251950",
    "20230513-123126.658218",
    "20230513-123142.002044",
    "20230513-123154.017733",
    "20230513-123155.736491",
    "20230513-123204.299038",
    "20230513-123207.720931",

]
# Legend text per ECG, same order and length as JOB_IDS.
# Leave HOURS_BEFORE_PCI empty to use the time parsed from the job ID, and PRED_OMI empty to leave it out.
HOURS_BEFORE_PCI = [22,20.8,15,10.4,9,6.9,3.2     # hours from this ECG to PCI, e.g. 5.5
]
PRED_OMI = [ 0.02,0.02,0.13,0.37,0.60,0.69,0.44         # predicted OMI per ECG (class or probability), shown in parentheses
]
OUT_PATH ="./plot_ecgs/Not identified on first ECG/patient_4/median_series.png"
TITLE = ""
REBASELINE = True        # shift each median beat so its PR segment is at zero

# Same switches as HP in coral_ordinal_inference_3class.py.
# Note: with minmax_scale the y-axis is no longer in mV, and each ECG is scaled on its own,
# so amplitude changes between ECGs are no longer visible.
PREPROCESS = {
    "rmv_blw":       True,
    "notch_filter":  True,
    "low_pass":      True,
    "minmax_scale":  True,
}

# --- Signal settings (keep in sync with plot_ecgs.py) ---
FS = 500                 # common sampling rate all ECGs are brought to
UNIT_TO_MV = 0.00488     # raw value -> mV (GE MUSE: 4.88 uV per LSB)
# Per-FS override of UNIT_TO_MV. Fill in the 1000 Hz value from the source metadata once confirmed.
UNIT_TO_MV_BY_FS = {500: UNIT_TO_MV, 1000: UNIT_TO_MV}
LEAD_NAMES = ["I", "II", "III", "aVR", "aVL", "aVF",
              "V1", "V2", "V3", "V4", "V5", "V6"]  # column order in the csv
LEAD_II = 1
LAYOUT = [["I", "aVR", "V1", "V4"],
          ["II", "aVL", "V2", "V5"],
          ["III", "aVF", "V3", "V6"]]

PRE = 0.35               # s before the R peak in each beat window
POST = 0.55              # s after the R peak
CMAP = "Reds"            # light red far from PCI -> dark red close to PCI
CMAP_RANGE = (0.3, 1.0)  # part of the colormap used (skip the near-white start)


def ecg_colors(n, hours=None):
    """One colour per ECG. With hours (before PCI) the shade follows the hours: the ECG furthest from PCI
    is lightest and 0 h is darkest. Without hours, ECGs get darker in list order."""
    lo, hi = CMAP_RANGE
    if hours is not None and all(isinstance(h, (int, float)) for h in hours):
        h = np.abs(np.asarray(hours, dtype=float))
        frac = 1 - h / h.max() if h.max() > 0 else np.ones_like(h)
    else:
        frac = np.linspace(0, 1, n)
    return plt.get_cmap(CMAP)(lo + (hi - lo) * frac)


def load_ecg(job_id, ecg_path=ECG_PATH):
    """Returns (T, 12) in mV at FS Hz, and the original sampling rate."""
    ecg = np.loadtxt(os.path.join(ecg_path, job_id + ".csv"), delimiter=",")
    ecg = np.reshape(ecg, (-1, 12), order="A")
    fs = 1000 if ecg.shape[0] == 10000 else 500     # 10 s recordings
    ecg = ecg * UNIT_TO_MV_BY_FS[fs]
    if fs != FS:
        ecg = signal.resample_poly(ecg, FS, fs, axis=0)
    return ecg, fs


def preprocess(ecg):
    """ecg: (T, 12) at FS. Same steps and order as in coral_ordinal_inference_3class.py, which
    work on a batch (N, T, 12), so the single ECG is wrapped as a batch of one."""
    X = ecg[None].astype(np.float32)
    if PREPROCESS["rmv_blw"]:
        X = remove_baseline_wander(X, fs=FS)
    if PREPROCESS["notch_filter"]:
        X = notch_filter(X)
    if PREPROCESS["low_pass"]:
        X = lowpass_filter(X)
    if PREPROCESS["minmax_scale"]:
        X = minmax_scale_pr_patient_pr_lead(X)
    return np.asarray(X)[0]


def rebaseline_pr(beat):
    """beat: (N, 12). Shift every lead so the PR segment sits at zero.

    The QRS onset is found from the 12-lead spatial velocity (walking back from its maximum until it
    drops below 15% of that maximum); the PR segment is the short stretch just before that onset.
    Leads that are NaN are left untouched; the beat is returned unchanged if no window fits."""
    ok = ~np.isnan(beat).any(axis=0)
    if ok.sum() < 3:
        return beat
    b = beat[:, ok].astype(float)
    sv = np.sqrt((np.diff(b, axis=0) ** 2).sum(1))
    pk = int(np.argmax(sv))                                              # steepest part of the QRS
    on = pk
    while on > 0 and sv[on] > 0.15 * sv[pk]:
        on -= 1                                                          # QRS onset
    w, gap = max(int(0.02 * FS), 3), max(int(0.005 * FS), 1)              # 20 ms window, 5 ms before onset
    lo, hi = on - gap - w, on - gap
    if lo < 0:
        return beat
    out = beat.copy()
    out[:, ok] = b - b[lo:hi].mean(axis=0)
    return out


def median_beats_from_ecg(ecg, rebaseline=True):
    """ecg: (T, 12) at FS. Returns (time axis in s, (N, 12) median beats, number of beats used)."""
    offsets = np.arange(-int(round(PRE * FS)), int(round(POST * FS)))
    t = offsets / FS
    out = np.full((len(offsets), ecg.shape[1]), np.nan)

    try:
        clean = preprocess(ecg)
        lead_ii = nk.ecg_clean(ecg[:, LEAD_II], sampling_rate=FS, method="neurokit")
        r_peaks = nk.ecg_findpeaks(lead_ii, sampling_rate=FS, method="neurokit",
                                   show=False)["ECG_R_Peaks"]
    except Exception as e:
        print(f"  preprocessing / R-peak detection failed: {e}")
        return t, out, 0

    # Keep only beats whose whole window lies inside the recording
    r_peaks = np.asarray([r for r in r_peaks if r + offsets[0] >= 0 and r + offsets[-1] < len(clean)])
    if len(r_peaks) == 0:
        return t, out, 0
    beats = clean[r_peaks[:, None] + offsets[None, :]]                   # (n_beats, N, 12)
    out = np.nanmedian(beats, axis=0)
    return t, (rebaseline_pr(out) if rebaseline else out), len(r_peaks)


def job_label(job_id):
    """Job IDs are timestamps (YYYYMMDD-HHMMSS.ffffff); show them as readable date/time if possible."""
    try:
        return datetime.strptime(job_id, "%Y%m%d-%H%M%S.%f").strftime("%Y-%m-%d %H:%M")
    except ValueError:
        return job_id


def legend_label(i, job_id):
    if HOURS_BEFORE_PCI:
        h = HOURS_BEFORE_PCI[i]
        label = f"{h:.1f} h before PCI" if isinstance(h, (int, float)) else str(h)
    else:
        label = job_label(job_id)
    if PRED_OMI:
        pred = PRED_OMI[i]
        pred = f"{pred:.2f}" if isinstance(pred, float) else str(pred)
        label += f"  (predicted OMI: {pred})"
    return label


def plot_median_series(series, colors, title=""):
    """series: list of (label, t, beat (N, 12)) in chronological order; colors: one per series."""
    n_rows, n_cols = len(LAYOUT), len(LAYOUT[0])
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(3.2 * n_cols, 2.8 * n_rows),
                             sharex=True, sharey=True)

    for r, row in enumerate(LAYOUT):
        for c, lead in enumerate(row):
            ax = axes[r, c]
            j = LEAD_NAMES.index(lead)
            for (label, t, beat), color in zip(series, colors):
                ax.plot(t, beat[:, j], color=color, linewidth=1.2, label=label)
            ax.axhline(0, color="0.6", linewidth=0.6, zorder=0)
            ax.axvline(0, color="0.85", linewidth=0.6, zorder=0)          # R peak
            ax.set_title(lead, loc="left", fontsize=10, fontweight="bold")
            ax.grid(True, color="0.92", linewidth=0.5)
            if c == 0:
                ax.set_ylabel("mV")
            if r == n_rows - 1:
                ax.set_xlabel("time from R peak (s)")

    handles, labels = axes[0, 0].get_legend_handles_labels()
    ncol = min(len(series), 3)
    fig.legend(handles, labels, loc="lower center", ncol=ncol, frameon=False,
               title="ECG (first → last)")
    fig.suptitle(title)
    fig.tight_layout(rect=(0, 0.04 + 0.03 * ((len(series) - 1) // ncol + 1), 1, 0.97))
    return fig


for name, values in [("HOURS_BEFORE_PCI", HOURS_BEFORE_PCI), ("PRED_OMI", PRED_OMI)]:
    if values and len(values) != len(JOB_IDS):
        raise SystemExit(f"{name} has {len(values)} entries but JOB_IDS has {len(JOB_IDS)}")

series, kept = [], []    # kept: index into JOB_IDS of each plotted ECG
for i, job_id in enumerate(JOB_IDS):
    ecg, fs = load_ecg(job_id)
    t, beat, n_beats = median_beats_from_ecg(ecg, rebaseline=REBASELINE)
    print(f"{job_id}: {fs} Hz, {n_beats} beats in median")
    if n_beats == 0:
        print("  no beats found, skipped")
        continue
    series.append((legend_label(i, job_id), t, beat))
    kept.append(i)

if not series:
    raise SystemExit("No median beats could be computed")
colors = ecg_colors(len(series), [HOURS_BEFORE_PCI[i] for i in kept] if HOURS_BEFORE_PCI else None)
fig = plot_median_series(series, colors, TITLE)
os.makedirs(os.path.dirname(OUT_PATH) or ".", exist_ok=True)
fig.savefig(OUT_PATH, dpi=300)
print(f"saved {OUT_PATH}")
plt.show()
