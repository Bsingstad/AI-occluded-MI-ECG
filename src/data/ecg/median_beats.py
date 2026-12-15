<<<<<<< Updated upstream
"""Median-beat extraction (NeuroKit2) and waveform features for 12-lead ECGs.

Input ECGs are arrays of shape (T, 12) sampled at `fs` Hz (lead order I, II, III,
aVR, aVL, aVF, V1-V6), i.e. one row of the (n, samples, leads) arrays used by
ECGDataset. For each ECG:

1. every lead is cleaned with nk.ecg_clean (0.5 Hz high-pass + powerline filter);
2. R peaks are detected with nk.ecg_peaks on the candidate lead giving the most
   regular, physiologically plausible rhythm, then snapped to the maximum of the
   12-lead vector magnitude so that every lead shares one anchor per beat;
3. a window of PRE samples before / POST samples after each anchor is cut out,
   beats that correlate poorly with the median template (ectopics, noise) are
   dropped, and the sample-wise median over the remaining beats is the median beat;
4. QRS onset / offset are taken from the spatial velocity (12-lead derivative magnitude) of
   the median beat at 15% of its peak, and T-wave end from the 12-lead vector magnitude after
   the QRS; the median beat is then re-baselined on the PR segment just before QRS onset.
   (Validated against GE/MUSE global measurements on the SCD dataset: this was closer than
   single-lead nk.ecg_delineate DWT fiducials -- QRS bias -8 ms vs +28 ms, MAE 25 vs 41 ms.)

Fiducials are expressed as indices into the median-beat window (anchor at index PRE).
"""

import numpy as np
import pandas as pd
import neurokit2 as nk
from scipy.ndimage import uniform_filter1d

LEADS = ["I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6"]
PRE, POST = 150, 250                 # samples at 500 Hz: 300 ms before / 500 ms after the anchor
WIN = PRE + POST
DETECTION_LEADS = [1, 10, 0, 9, 5, 11, 2]   # II, V5, I, V4, aVF, V6, III (positive-QRS leads first)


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
    clean = np.column_stack([nk.ecg_clean(ecg[:, l], sampling_rate=fs, method="neurokit") for l in range(12)])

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
    beats, used = beats[keep], full[keep]
    median = np.median(beats, axis=0).T                                    # (12, WIN)

    qon, qoff, toff, median, ok = _fiducials_from_beat(median, fs)

    rr = np.diff(anchors) / fs
    rr = rr[(rr > 0.3) & (rr < 2.0)]
    return dict(beat=median.astype(np.float32), qon=qon, qoff=qoff, toff=toff, fiducials_ok=ok,
                n_beats=len(anchors), n_used=int(keep.sum()),
                hr=float(60 / np.median(rr)) if len(rr) else np.nan, ref_lead=int(ref_lead))


def extract_median_beats(X, fs=500, verbose=True):
    """X: (N, T, 12). Returns beats (N, 12, WIN) [NaN where extraction failed] and a
    DataFrame with the fiducials and quality information."""
    n = len(X)
    beats = np.full((n, 12, WIN), np.nan, dtype=np.float32)
    rows = []
    iterator = range(n)
    if verbose:
        from tqdm import tqdm
        iterator = tqdm(iterator, desc="Median beats (NeuroKit2)")
    for i in iterator:
        try:
            res = extract_median_beat(X[i], fs=fs)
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
FEATURE_NAMES = [f"{f}|{l}" for f in PER_LEAD_FEATURES for l in LEADS] + ["t_over_r|global"]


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
=======
"""Median-beat extraction (NeuroKit2) and waveform features for 12-lead ECGs.

Input ECGs are arrays of shape (T, 12) sampled at `fs` Hz (lead order I, II, III,
aVR, aVL, aVF, V1-V6), i.e. one row of the (n, samples, leads) arrays used by
ECGDataset. For each ECG:

1. every lead is cleaned with nk.ecg_clean (0.5 Hz high-pass + powerline filter);
2. R peaks are detected with nk.ecg_peaks on the candidate lead giving the most
   regular, physiologically plausible rhythm, then snapped to the maximum of the
   12-lead vector magnitude so that every lead shares one anchor per beat;
3. a window of PRE samples before / POST samples after each anchor is cut out,
   beats that correlate poorly with the median template (ectopics, noise) are
   dropped, and the sample-wise median over the remaining beats is the median beat;
4. QRS onset / offset are taken from the spatial velocity (12-lead derivative magnitude) of
   the median beat at 15% of its peak, and T-wave end from the 12-lead vector magnitude after
   the QRS; the median beat is then re-baselined on the PR segment just before QRS onset.
   (Validated against GE/MUSE global measurements on the SCD dataset: this was closer than
   single-lead nk.ecg_delineate DWT fiducials -- QRS bias -8 ms vs +28 ms, MAE 25 vs 41 ms.)

Fiducials are expressed as indices into the median-beat window (anchor at index PRE).
"""

import numpy as np
import pandas as pd
import neurokit2 as nk
from scipy.ndimage import uniform_filter1d

LEADS = ["I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6"]
PRE, POST = 150, 250                 # samples at 500 Hz: 300 ms before / 500 ms after the anchor
WIN = PRE + POST
DETECTION_LEADS = [1, 10, 0, 9, 5, 11, 2]   # II, V5, I, V4, aVF, V6, III (positive-QRS leads first)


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
    clean = np.column_stack([nk.ecg_clean(ecg[:, l], sampling_rate=fs, method="neurokit") for l in range(12)])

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
    beats, used = beats[keep], full[keep]
    median = np.median(beats, axis=0).T                                    # (12, WIN)

    qon, qoff, toff, median, ok = _fiducials_from_beat(median, fs)

    rr = np.diff(anchors) / fs
    rr = rr[(rr > 0.3) & (rr < 2.0)]
    return dict(beat=median.astype(np.float32), qon=qon, qoff=qoff, toff=toff, fiducials_ok=ok,
                n_beats=len(anchors), n_used=int(keep.sum()),
                hr=float(60 / np.median(rr)) if len(rr) else np.nan, ref_lead=int(ref_lead))


def extract_median_beats(X, fs=500, verbose=True):
    """X: (N, T, 12). Returns beats (N, 12, WIN) [NaN where extraction failed] and a
    DataFrame with the fiducials and quality information."""
    n = len(X)
    beats = np.full((n, 12, WIN), np.nan, dtype=np.float32)
    rows = []
    iterator = range(n)
    if verbose:
        from tqdm import tqdm
        iterator = tqdm(iterator, desc="Median beats (NeuroKit2)")
    for i in iterator:
        try:
            res = extract_median_beat(X[i], fs=fs)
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
FEATURE_NAMES = [f"{f}|{l}" for f in PER_LEAD_FEATURES for l in LEADS] + ["t_over_r|global"]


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
>>>>>>> Stashed changes
