<<<<<<< Updated upstream
"""Make median-beat arrays from the ECG npy files saved by load_ecg (./data/processed/*_{fs}hz.npy).

For every input file  <name>_500hz.npy  (N, T, 12)  this writes  <name>_500hz_median.npy
with shape (N, 250, 12): the same (samples, leads) layout as the input, so it can be fed to
ECGDataset directly. Row i is the median beat of ECG i; rows where no beat could be extracted
are NaN, so the row order always matches the source npy and its label file.

Median beats are built with NeuroKit2 (same recipe as process_ecgs in plot_median_beats_*.py):
  1. every lead is cleaned with nk.ecg_clean;
  2. R peaks are found on cleaned lead II with nk.ecg_findpeaks;
  3. each lead is cut into beats around those R peaks with nk.ecg_segment;
  4. beats are resampled to 250 samples and the sample-wise median is taken;
  5. each lead is shifted so that the PR segment (flattest stretch just before the QRS) is at zero,
     so ST deviation is measured from the isoelectric line (skip with --no-rebaseline).

Usage:
    python make_median_beats.py                                  # all *_500hz.npy in ./data/processed
    python make_median_beats.py data/processed/test_ecgs_500hz.npy
    python make_median_beats.py --overwrite
"""

import argparse
import glob
import os

import neurokit2 as nk
import numpy as np
from scipy import signal
from tqdm import tqdm

FS = 500
N_SAMPLES = 250          # length of each median beat after resampling
LEAD_II = 1
PROCESSED_DIR = "./data/processed"


def median_beat(beats):
    """beats: dict returned by nk.ecg_segment. Returns the (N_SAMPLES,) median beat."""
    stacked = np.asarray([signal.resample(np.asarray(b["Signal"]), N_SAMPLES) for b in beats.values()])
    return np.nanmedian(stacked, axis=0)


def rebaseline_pr(beat):
    """beat: (N_SAMPLES, 12). Shift every lead so the PR segment sits at zero.

    The QRS onset is found from the 12-lead spatial velocity (walking back from its maximum until it
    drops below 15% of that maximum); the PR segment is the short stretch just before that onset. All
    windows are beat-relative, so they do not depend on the heart rate. Leads that are NaN are left
    untouched; the beat is returned unchanged if no window fits."""
    n = beat.shape[0]
    ok = ~np.isnan(beat).any(axis=0)
    if ok.sum() < 3:
        return beat
    b = beat[:, ok].astype(float)
    sv = np.sqrt((np.diff(b, axis=0) ** 2).sum(1))
    pk = int(np.argmax(sv))                                              # steepest part of the QRS
    on = pk
    while on > 0 and sv[on] > 0.15 * sv[pk]:
        on -= 1                                                          # QRS onset
    w, gap = max(int(0.03 * n), 3), max(int(0.01 * n), 1)                # ~7 and ~2 samples
    lo, hi = on - gap - w, on - gap
    if lo < 0:
        return beat
    out = beat.copy()
    out[:, ok] = (b - b[lo:hi].mean(axis=0)).astype(beat.dtype)
    return out


def median_beats_from_ecg(ecg, fs, rebaseline=True):
    """ecg: (T, 12). Returns (N_SAMPLES, 12); NaN columns for leads that could not be processed."""
    ecg = np.nan_to_num(np.asarray(ecg, dtype=float))
    out = np.full((N_SAMPLES, ecg.shape[1]), np.nan, dtype=np.float32)

    try:
        clean = [nk.ecg_clean(ecg[:, j], sampling_rate=fs, method="neurokit") for j in range(ecg.shape[1])]
        r_peaks = nk.ecg_findpeaks(clean[LEAD_II], sampling_rate=fs, method="neurokit", show=False)["ECG_R_Peaks"]
    except Exception:
        return out

    for j, lead in enumerate(clean):
        try:
            beats = nk.ecg_segment(lead, rpeaks=r_peaks, sampling_rate=fs, show=False)
            out[:, j] = median_beat(beats)
        except Exception:
            pass                                    # leave this lead as NaN
    return rebaseline_pr(out) if rebaseline else out


def median_path(path):
    return os.path.splitext(path)[0] + "_median.npy"


def make_median_file(path, fs, overwrite=False, rebaseline=True):
    out_path = median_path(path)
    if os.path.isfile(out_path) and not overwrite:
        print(f"{out_path} already exists, skipping (use --overwrite to redo)")
        return

    X = np.load(path, mmap_mode="r")
    print(f"{path}: {X.shape}")
    median = np.stack([median_beats_from_ecg(X[i], fs, rebaseline)
                       for i in tqdm(range(len(X)), desc="Median beats")])

    n_fail = int(np.isnan(median).all(axis=(1, 2)).sum())
    n_partial = int(np.isnan(median).any(axis=(1, 2)).sum()) - n_fail
    print(f"  median beats {median.shape}: {n_fail} ECGs failed completely, "
          f"{n_partial} have one or more NaN leads")
    np.save(out_path, median)
    print(f"  saved {out_path}")


def get_parser():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("files", nargs="*",
                        help=f"ECG npy files (N, T, 12). Default: all *_{FS}hz.npy in {PROCESSED_DIR}")
    parser.add_argument("--fs", type=int, default=FS, help="sampling rate of the ECGs (default 500)")
    parser.add_argument("--overwrite", action="store_true", help="recompute existing *_median.npy files")
    parser.add_argument("--no-rebaseline", action="store_true",
                        help="skip shifting each beat so that its PR segment is at zero")
    return parser


if __name__ == "__main__":
    args = get_parser().parse_args()
    files = args.files or sorted(glob.glob(os.path.join(PROCESSED_DIR, f"*_{args.fs}hz.npy")))
    files = [f for f in files if not f.endswith("_median.npy")]
    if not files:
        raise SystemExit(f"No input files found in {PROCESSED_DIR}")
    for f in files:
        make_median_file(f, args.fs, args.overwrite, rebaseline=not args.no_rebaseline)
=======
"""Make median-beat arrays from the ECG npy files saved by load_ecg (./data/processed/*_{fs}hz.npy).

For every input file  <name>_500hz.npy  (N, T, 12)  this writes  <name>_500hz_median.npy
with shape (N, 250, 12): the same (samples, leads) layout as the input, so it can be fed to
ECGDataset directly. Row i is the median beat of ECG i; rows where no beat could be extracted
are NaN, so the row order always matches the source npy and its label file.

Median beats are built with NeuroKit2 (same recipe as process_ecgs in plot_median_beats_*.py):
  1. every lead is cleaned with nk.ecg_clean;
  2. R peaks are found on cleaned lead II with nk.ecg_findpeaks;
  3. each lead is cut into beats around those R peaks with nk.ecg_segment;
  4. beats are resampled to 250 samples and the sample-wise median is taken;
  5. each lead is shifted so that the PR segment (flattest stretch just before the QRS) is at zero,
     so ST deviation is measured from the isoelectric line (skip with --no-rebaseline).

Usage:
    python make_median_beats.py                                  # all *_500hz.npy in ./data/processed
    python make_median_beats.py data/processed/test_ecgs_500hz.npy
    python make_median_beats.py --overwrite
"""

import argparse
import glob
import os

import neurokit2 as nk
import numpy as np
from scipy import signal
from tqdm import tqdm

FS = 500
N_SAMPLES = 250          # length of each median beat after resampling
LEAD_II = 1
PROCESSED_DIR = "./data/processed"


def median_beat(beats):
    """beats: dict returned by nk.ecg_segment. Returns the (N_SAMPLES,) median beat."""
    stacked = np.asarray([signal.resample(np.asarray(b["Signal"]), N_SAMPLES) for b in beats.values()])
    return np.nanmedian(stacked, axis=0)


def rebaseline_pr(beat):
    """beat: (N_SAMPLES, 12). Shift every lead so the PR segment sits at zero.

    The QRS onset is found from the 12-lead spatial velocity (walking back from its maximum until it
    drops below 15% of that maximum); the PR segment is the short stretch just before that onset. All
    windows are beat-relative, so they do not depend on the heart rate. Leads that are NaN are left
    untouched; the beat is returned unchanged if no window fits."""
    n = beat.shape[0]
    ok = ~np.isnan(beat).any(axis=0)
    if ok.sum() < 3:
        return beat
    b = beat[:, ok].astype(float)
    sv = np.sqrt((np.diff(b, axis=0) ** 2).sum(1))
    pk = int(np.argmax(sv))                                              # steepest part of the QRS
    on = pk
    while on > 0 and sv[on] > 0.15 * sv[pk]:
        on -= 1                                                          # QRS onset
    w, gap = max(int(0.03 * n), 3), max(int(0.01 * n), 1)                # ~7 and ~2 samples
    lo, hi = on - gap - w, on - gap
    if lo < 0:
        return beat
    out = beat.copy()
    out[:, ok] = (b - b[lo:hi].mean(axis=0)).astype(beat.dtype)
    return out


def median_beats_from_ecg(ecg, fs, rebaseline=True):
    """ecg: (T, 12). Returns (N_SAMPLES, 12); NaN columns for leads that could not be processed."""
    ecg = np.nan_to_num(np.asarray(ecg, dtype=float))
    out = np.full((N_SAMPLES, ecg.shape[1]), np.nan, dtype=np.float32)

    try:
        clean = [nk.ecg_clean(ecg[:, j], sampling_rate=fs, method="neurokit") for j in range(ecg.shape[1])]
        r_peaks = nk.ecg_findpeaks(clean[LEAD_II], sampling_rate=fs, method="neurokit", show=False)["ECG_R_Peaks"]
    except Exception:
        return out

    for j, lead in enumerate(clean):
        try:
            beats = nk.ecg_segment(lead, rpeaks=r_peaks, sampling_rate=fs, show=False)
            out[:, j] = median_beat(beats)
        except Exception:
            pass                                    # leave this lead as NaN
    return rebaseline_pr(out) if rebaseline else out


def median_path(path):
    return os.path.splitext(path)[0] + "_median.npy"


def make_median_file(path, fs, overwrite=False, rebaseline=True):
    out_path = median_path(path)
    if os.path.isfile(out_path) and not overwrite:
        print(f"{out_path} already exists, skipping (use --overwrite to redo)")
        return

    X = np.load(path, mmap_mode="r")
    print(f"{path}: {X.shape}")
    median = np.stack([median_beats_from_ecg(X[i], fs, rebaseline)
                       for i in tqdm(range(len(X)), desc="Median beats")])

    n_fail = int(np.isnan(median).all(axis=(1, 2)).sum())
    n_partial = int(np.isnan(median).any(axis=(1, 2)).sum()) - n_fail
    print(f"  median beats {median.shape}: {n_fail} ECGs failed completely, "
          f"{n_partial} have one or more NaN leads")
    np.save(out_path, median)
    print(f"  saved {out_path}")


def get_parser():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("files", nargs="*",
                        help=f"ECG npy files (N, T, 12). Default: all *_{FS}hz.npy in {PROCESSED_DIR}")
    parser.add_argument("--fs", type=int, default=FS, help="sampling rate of the ECGs (default 500)")
    parser.add_argument("--overwrite", action="store_true", help="recompute existing *_median.npy files")
    parser.add_argument("--no-rebaseline", action="store_true",
                        help="skip shifting each beat so that its PR segment is at zero")
    return parser


if __name__ == "__main__":
    args = get_parser().parse_args()
    files = args.files or sorted(glob.glob(os.path.join(PROCESSED_DIR, f"*_{args.fs}hz.npy")))
    files = [f for f in files if not f.endswith("_median.npy")]
    if not files:
        raise SystemExit(f"No input files found in {PROCESSED_DIR}")
    for f in files:
        make_median_file(f, args.fs, args.overwrite, rebaseline=not args.no_rebaseline)
>>>>>>> Stashed changes
