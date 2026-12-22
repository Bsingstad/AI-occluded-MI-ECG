"""Median heartbeats and waveform features (NeuroKit2).

Two kinds of median beat are available:

* `normalised_median_beats`: every beat is stretched to 250 samples, so heart rate has no influence. Used by
  default in the subtyping analysis.
* `extract_median_beats`: beats keep their time scale. This gives the QRS and T-wave limits that the
  waveform features need. Steps:
    1. clean every lead with nk.ecg_clean;
    2. find R peaks in the lead with the most regular rhythm, and move each peak to the maximum of the
       12-lead vector magnitude so that all leads share one anchor per beat;
    3. cut a window around each anchor, drop beats that do not resemble the others (ectopics, noise), and
       take the median;
    4. find QRS onset and offset from the spatial velocity (15% of its peak) and the T-wave end from the
       vector magnitude, and set the PR segment to zero.
  Compared with GE/MUSE measurements on the SCD dataset, this was closer than nk.ecg_delineate (QRS bias
  -8 ms against +28 ms).

ECGs have shape (samples, 12) in the lead order I, II, III, aVR, aVL, aVF, V1-V6.
"""

from pathlib import Path

import neurokit2 as nk
import numpy as np
import pandas as pd
from scipy import signal
from scipy.ndimage import uniform_filter1d
from tqdm import tqdm

from omi_ecg.data.ecg_files import LEADS

LEAD_II = 1
N_SAMPLES = 250                      # length of a normalised median beat
PRE, POST = 150, 250                 # samples at 500 Hz: 300 ms before / 500 ms after the anchor
WIN = PRE + POST
DETECTION_LEADS = [1, 10, 0, 9, 5, 11, 2]   # II, V5, I, V4, aVF, V6, III (positive-QRS leads first)


# ---------------------------------------------------------------------------
# Beats normalised for heart rate
# ---------------------------------------------------------------------------

def load_normalised_median_beats(path, ecgs, fs):
    """Median beats of shape (ECGs, 12, 250). They are saved in `path` the first time."""
    path = Path(path)
    if not path.is_file():
        np.save(path, np.stack([normalised_median_beats(ecg, fs) for ecg in tqdm(ecgs, desc="Median beats")]))
    beats = np.load(path)
    if len(beats) != len(ecgs):
        raise ValueError(f"{path} has {len(beats)} rows but there are {len(ecgs)} ECGs. Delete it and run again.")
    return beats.transpose(0, 2, 1)


def normalised_median_beats(ecg, fs):
    """ecg: (T, 12). Returns (N_SAMPLES, 12), with NaN for leads that could not be processed.

    The PR segment is set to zero, so ST deviation is measured from the isoelectric line."""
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
            out[:, j] = _median_of_beats(beats)
        except Exception:
            pass                                    # leave this lead as NaN
    return rebaseline_pr(out)


def _median_of_beats(beats):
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


# ---------------------------------------------------------------------------
# Beats with QRS and T-wave limits
# ---------------------------------------------------------------------------

def _detect_rpeaks(clean, fs):
    """R peaks from the candidate lead with the most regular plausible rhythm."""
    best, best_score = None, -1.0
    for lead in DETECTION_LEADS:
        try:
            _, info = nk.ecg_peaks(clean[:, lead], sampling_rate=fs, method="neurokit")
        except Exception:
            continue
        r = np.asarray(info["ECG_R_Peaks"], dtype=int)
        if len(r) < 3:
            continue
        rr = np.diff(r) / fs
        ok = (rr > 0.3) & (rr < 2.0)
        if ok.sum() < 2:
            continue
        score = ok.sum() * (1 - min(rr[ok].std() / rr[ok].mean(), 0.5))
        if score > best_score:
            best, best_score = (lead, r), score
    return best


def _snap_to_vector_peak(clean, r, fs, half_ms=50):
    """Move each detected R peak to the maximum 12-lead vector magnitude within +-half_ms."""
    vm = np.sqrt(((clean - np.median(clean, axis=0)) ** 2).sum(1))
    half = int(half_ms * fs / 1000)
    out = []
    for p in r:
        lo, hi = max(p - half, 0), min(p + half + 1, len(vm))
        out.append(lo + int(np.argmax(vm[lo:hi])))
    return np.asarray(out)


def _fiducials_from_beat(beat, fs, frac=0.15):
    """QRS onset / offset (spatial velocity at `frac` of its peak) and T-wave end (vector magnitude
    after the QRS, bounded to 80-320 ms after QRS offset). Indices into the window.
    Returns (qon, qoff, toff, baseline-corrected beat, ok)."""
    d = np.diff(beat, axis=1)
    sv = uniform_filter1d(np.sqrt((d ** 2).sum(0)), 5)
    lo, hi = PRE - 40, PRE + 40
    pk = lo + int(np.argmax(sv[lo:hi]))
    thr = frac * sv[pk]
    on = pk
    while on > 25 and sv[on] > thr:
        on -= 1
    off = pk
    while off < len(sv) - 2 and sv[off] > thr:
        off += 1

    base = np.median(beat[:, max(on - 20, 0):max(on - 5, 1)], axis=1, keepdims=True)
    y = beat - base
    vm = uniform_filter1d(np.sqrt((y ** 2).sum(0)), 9)
    t_lo, t_hi = off + int(0.04 * fs), min(off + int(0.30 * fs), WIN - 2)
    te = np.nan
    if t_hi > t_lo:
        tp = t_lo + int(np.argmax(vm[t_lo:t_hi]))
        te = tp
        while te < WIN - 2 and vm[te] > 0.15 * vm[tp]:
            te += 1
        te = float(np.clip(te, off + int(0.08 * fs), min(off + int(0.32 * fs), WIN - 1)))
    dur_ms = (off - on) * 1000 / fs
    ok = bool(np.isfinite(te) and 40 <= dur_ms <= 220)
    return float(on), float(off), te, y, ok


def extract_median_beat(ecg, fs=500, min_beats=4, corr_thresh=0.85):
    """ecg: (T, 12). Returns a dict, or None if no usable beats were found.

    keys: beat (12, WIN) baseline-corrected median beat; qon/qoff/toff (indices into the
    window, NaN if the fiducials were not plausible); fiducials_ok; n_beats, n_used,
    hr (bpm), ref_lead.
    """
    ecg = np.nan_to_num(np.asarray(ecg, dtype=float))
    if ecg.shape[0] < 2 * fs:
        return None
    clean = np.column_stack([nk.ecg_clean(ecg[:, lead], sampling_rate=fs, method="neurokit") for lead in range(12)])

    det = _detect_rpeaks(clean, fs)
    if det is None:
        return None
    ref_lead, r = det
    anchors = _snap_to_vector_peak(clean, r, fs)
    anchors = np.unique(anchors)
    full = anchors[(anchors - PRE >= 0) & (anchors + POST <= len(clean))]
    if len(full) < min_beats:
        return None

    beats = np.stack([clean[a - PRE:a + POST, :] for a in full])          # (n, WIN, 12)
    template = np.median(beats, axis=0)
    corr = np.array([np.corrcoef(b.ravel(), template.ravel())[0, 1] for b in beats])
    keep = corr >= corr_thresh
    if keep.sum() < min_beats:                                            # noisy: keep the best ones
        keep = corr >= np.sort(corr)[-min(min_beats, len(corr))]
    beats = beats[keep]
    median = np.median(beats, axis=0).T                                    # (12, WIN)

    qon, qoff, toff, median, ok = _fiducials_from_beat(median, fs)

    rr = np.diff(anchors) / fs
    rr = rr[(rr > 0.3) & (rr < 2.0)]
    return dict(beat=median.astype(np.float32), qon=qon, qoff=qoff, toff=toff, fiducials_ok=ok,
                n_beats=len(anchors), n_used=int(keep.sum()),
                hr=float(60 / np.median(rr)) if len(rr) else np.nan, ref_lead=int(ref_lead))


def extract_median_beats(X, fs=500):
    """X: (N, T, 12). Returns beats (N, 12, WIN) [NaN where extraction failed] and a
    DataFrame with the fiducials and quality information."""
    if fs != 500:
        raise ValueError(f"The beat window is defined in samples at 500 Hz, but the ECGs have {fs} Hz")
    beats = np.full((len(X), 12, WIN), np.nan, dtype=np.float32)
    rows = []
    for i, ecg in enumerate(tqdm(X, desc="Median beats")):
        try:
            res = extract_median_beat(ecg, fs=fs)
        except Exception:
            res = None
        if res is None:
            rows.append(dict(ok=False, fiducials_ok=False, qon=np.nan, qoff=np.nan, toff=np.nan,
                             n_beats=0, n_used=0, hr=np.nan, ref_lead=-1))
            continue
        beats[i] = res["beat"]
        rows.append(dict(ok=True, **{k: res[k] for k in
                                     ["fiducials_ok", "qon", "qoff", "toff", "n_beats", "n_used", "hr", "ref_lead"]}))
    return beats, pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Waveform features (paper-style "slurring" measures + standard voltages)
# ---------------------------------------------------------------------------

PER_LEAD_FEATURES = [
    # known: standard-style voltages / areas
    "r_peak_amp", "qrs_ptp", "qrs_area", "st_j60", "t_peak_amp", "t_area",
    # novel: morphology texture (d1 / d2 = mean |1st| / |2nd| voltage difference over the QRS
    # downstroke; *_norm divides by the QRS peak-to-peak so voltage does not matter)
    "post_d1", "post_d2", "pre_d1", "pre_d2", "post_d1_norm", "post_d2_norm", "term_slope",
]
NOVEL = {"post_d1", "post_d2", "pre_d1", "pre_d2", "post_d1_norm", "post_d2_norm", "term_slope", "t_over_r"}
FEATURE_NAMES = [f"{feature}|{lead}" for feature in PER_LEAD_FEATURES for lead in LEADS] + ["t_over_r|global"]


def beat_features(y, qon, qoff, toff):
    """y: baseline-corrected beat (12, W); qon / qoff / toff: QRS onset, QRS offset and T end
    as indices into y. Returns a vector ordered as FEATURE_NAMES."""
    W = y.shape[1]
    qon = int(np.clip(qon, 0, W - 6))
    qoff = int(np.clip(qoff, qon + 3, W - 3))
    toff = int(np.clip(toff, qoff + 3, W - 1))
    seg = y[:, qon:qoff + 1]
    vm = np.sqrt((seg ** 2).sum(0))
    rpk = qon + int(vm.argmax())
    l_post, l_pre = max(qoff - rpk, 1), max(rpk - qon, 1)
    post, pre = y[:, rpk:qoff + 1], y[:, qon:rpk + 1]
    ptp = seg.max(1) - seg.min(1)
    eps = 1e-6

    def d1(a, n):
        return np.abs(np.diff(a, axis=1)).sum(1) / n

    def d2(a, n):
        return np.abs(np.diff(a, n=2, axis=1)).sum(1) / n if a.shape[1] > 2 else np.zeros(a.shape[0])

    tseg = y[:, min(qoff + 20, W - 1):toff + 1]
    have_t = tseg.shape[1] > 0
    feats = {
        "r_peak_amp": y[:, rpk], "qrs_ptp": ptp, "qrs_area": seg.sum(1),
        "st_j60": y[:, min(qoff + 30, W - 1)],
        "t_peak_amp": tseg[np.arange(12), np.abs(tseg).argmax(1)] if have_t else np.full(12, np.nan),
        "t_area": tseg.sum(1) if have_t else np.full(12, np.nan),
        "post_d1": d1(post, l_post), "post_d2": d2(post, l_post),
        "pre_d1": d1(pre, l_pre), "pre_d2": d2(pre, l_pre),
        "post_d1_norm": d1(post, l_post) / (ptp + eps), "post_d2_norm": d2(post, l_post) / (ptp + eps),
        "term_slope": (y[:, qoff] - y[:, max(qoff - 10, qon)]) / 10.0,
    }
    tvm = np.sqrt((tseg ** 2).sum(0)).max() if have_t else np.nan
    return np.concatenate([feats[f] for f in PER_LEAD_FEATURES] + [[tvm / (vm.max() + eps)]])


def feature_frame(beats, meta):
    """Feature DataFrame (one row per ECG, NaN where the beat or its fiducials are unusable)."""
    out = np.full((len(beats), len(FEATURE_NAMES)), np.nan)
    for i in range(len(beats)):
        m = meta.iloc[i]
        if m["ok"] and m["fiducials_ok"]:
            out[i] = beat_features(beats[i], m["qon"], m["qoff"], m["toff"])
    return pd.DataFrame(out, columns=FEATURE_NAMES)
