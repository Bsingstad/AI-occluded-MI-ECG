"""Signal filtering and scaling. All functions take arrays of shape (ECGs, samples, leads)."""

import numpy as np
from scipy.signal import butter, filtfilt, iirnotch


def remove_baseline_wander(ecgs, fs, cutoff=0.5, order=5):
    b, a = butter(order, cutoff / (0.5 * fs), btype="high")
    return filtfilt(b, a, ecgs, axis=1)


def notch_filter(ecgs, fs, frequency=50, quality=30.0):
    """Remove power-line noise."""
    b, a = iirnotch(frequency, quality, fs)
    return filtfilt(b, a, ecgs, axis=1)


def lowpass_filter(ecgs, fs, cutoff=100, order=5):
    b, a = butter(order, cutoff / (0.5 * fs), btype="low")
    return filtfilt(b, a, ecgs, axis=1)


def minmax_scale(ecgs):
    """Scale every lead of every ECG to the range 0-1. Constant leads become 0."""
    low = ecgs.min(axis=1, keepdims=True)
    span = ecgs.max(axis=1, keepdims=True) - low
    return (ecgs - low) / np.where(span == 0, 1.0, span)


def zscore_scale(ecgs):
    """Give every lead of every ECG mean 0 and standard deviation 1. Constant leads become 0."""
    deviation = ecgs.std(axis=1, keepdims=True)
    return (ecgs - ecgs.mean(axis=1, keepdims=True)) / np.where(deviation == 0, 1.0, deviation)


def preprocess(ecgs, fs, baseline_wander, notch, lowpass, minmax, zscore_leads=False, leads=None, chunk_size=512):
    """Apply the selected steps and return a float32 array.

    Each ECG is processed on its own, so nothing leaks between training and validation data. Working in
    chunks keeps memory use low. `leads` selects lead numbers (0 = I, 1 = II, ...); None keeps all 12.
    """
    leads = list(range(ecgs.shape[2])) if leads is None else leads
    result = np.empty((len(ecgs), ecgs.shape[1], len(leads)), dtype=np.float32)
    for start in range(0, len(ecgs), chunk_size):
        chunk = np.asarray(ecgs[start:start + chunk_size][:, :, leads], dtype=np.float64)
        if baseline_wander:
            chunk = remove_baseline_wander(chunk, fs)
        if notch:
            chunk = notch_filter(chunk, fs)
        if lowpass:
            chunk = lowpass_filter(chunk, fs)
        if minmax:
            chunk = minmax_scale(chunk)
        if zscore_leads:
            chunk = zscore_scale(chunk)
        result[start:start + chunk_size] = chunk
    return result
