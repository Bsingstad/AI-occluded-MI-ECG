# Import the necessary libraries 
import os
import numpy as np
import matplotlib.pyplot as plt
from scipy import signal
from scipy.signal import butter, filtfilt
from tqdm import tqdm
import pandas as pd
import tensorflow as tf
import neurokit2 as nk
import argparse
import sys

from src.data.ecg.preprocess import read_label_file
from src.data.ecg.load_data import load_ecg_directly


def plot_12_lead_ecg(ecg_data, sampling_rate, description):
    leads = ["I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6"]
    if ecg_data.shape[1] != 12:
        raise ValueError("Expected 12 channels for 12-lead ECG data.")

    n_samples = ecg_data.shape[0]
    time = np.arange(n_samples) / sampling_rate

    fig, axes = plt.subplots(12, 1, figsize=(10, 15), sharex=True)
    for i in range(12):
        ax = axes[i]
        ax.plot(time, ecg_data[:, i], label=leads[i])
        ax.set_ylabel(leads[i])
        ax.grid(True)
        ax.legend(loc="upper right")

    axes[-1].set_xlabel("Time (s)")
    plt.tight_layout()
    plt.savefig("./reports/figures/" + description + ".png")


def resample_beats(beats):
    rsmp_beats = []
    for i in beats:
        i = np.asarray(i)
        f = signal.resample(i, 250)
        rsmp_beats.append(f)
    return np.asarray(rsmp_beats)


def median_beat(beat_dict):
    beats = [i['Signal'] for i in beat_dict.values()]
    beats = np.asarray(beats)
    rsmp_beats = resample_beats(beats)
    med_beat = np.nanmedian(rsmp_beats, axis=0)
    #med_beat = np.nanmean(rsmp_beats, axis=0)
    return med_beat


def process_ecgs(raw_ecg, sampling_rate=500):
    processed_ecgs = []
    for i in tqdm(range(len(raw_ecg))):
        leadII = raw_ecg[i][1]
        leadII_clean = nk.ecg_clean(leadII, sampling_rate=sampling_rate, method="neurokit")
        r_peaks = nk.ecg_findpeaks(leadII_clean, sampling_rate=sampling_rate, method="neurokit", show=False)

        twelve_leads = []
        for j in raw_ecg[i]:
            try:
                beats = nk.ecg_segment(j, rpeaks=r_peaks['ECG_R_Peaks'], sampling_rate=sampling_rate, show=False)
                med_beat = median_beat(beats)
            except:
                med_beat = np.ones(250) * np.nan
            twelve_leads.append(med_beat)

        processed_ecgs.append(twelve_leads)

    return np.asarray(processed_ecgs)


from scipy.signal import butter, filtfilt
import numpy as np

def bandpass_filter(signal_data, fs, lowcut=0.5, highcut=50, order=4):
    """
    Apply a Butterworth band-pass filter to ECG signals.
    
    Parameters:
        signal_data : np.ndarray
            1D (samples,), 2D (leads, samples) or 3D (n_signals, leads, samples)
        fs : float
            Sampling frequency (Hz)
        lowcut : float
            High-pass cutoff frequency (Hz)
        highcut : float
            Low-pass cutoff frequency (Hz)
        order : int
            Filter order
    
    Returns:
        filtered_signal : np.ndarray
            Same shape as input, band-pass filtered
    """
    # Avoid Nyquist issues
    nyq = 0.5 * fs
    if lowcut <= 0:
        lowcut = 0.01
    if highcut >= nyq:
        highcut = nyq * 0.99
    
    b, a = butter(order, [lowcut / nyq, highcut / nyq], btype='band')
    
    # 1D
    if signal_data.ndim == 1:
        return filtfilt(b, a, signal_data)
    
    # 2D: (leads, samples)
    elif signal_data.ndim == 2:
        filtered = np.zeros_like(signal_data)
        for i in range(signal_data.shape[0]):  # iterate over leads
            filtered[i, :] = filtfilt(b, a, signal_data[i, :])
        return filtered
    
    # 3D: (signals, leads, samples)
    elif signal_data.ndim == 3:
        filtered = np.zeros_like(signal_data)
        for i in range(signal_data.shape[0]):  # iterate over signals
            for j in range(signal_data.shape[1]):  # iterate over leads
                filtered[i, j, :] = filtfilt(b, a, signal_data[i, j, :])
        return filtered
    
    else:
        raise ValueError("signal_data must be 1D, 2D, or 3D array")



def lowpass_filter(signal_data, fs, cutoff=10, order=4):
    """
    Apply a low-pass Butterworth filter to 1D or 2D signal data.
    """
    if cutoff >= fs / 2:
        cutoff = fs / 2 * 0.99  # slightly below Nyquist

    nyq = 0.5 * fs
    normal_cutoff = cutoff / nyq
    b, a = butter(order, normal_cutoff, btype='low', analog=False)

    if signal_data.ndim == 1:
        return filtfilt(b, a, signal_data)
    elif signal_data.ndim == 2:
        filtered = np.zeros_like(signal_data)
        for i in range(signal_data.shape[0]):
            filtered[i, :] = filtfilt(b, a, signal_data[i, :])
        return filtered
    else:
        raise ValueError("signal_data must be 1D or 2D array")


def get_parser():
    parser = argparse.ArgumentParser(description='Train model(s).')
    parser.add_argument('-d', '--data_folder', type=str, required=True)
    return parser


def run(args):
    FS = 500
    CUTOFF = 50
    BINS = 5
    LEAD_LIST = ["I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6"]
    path = "./reports/test_results/final_dataset/"

    # Load test file (STEMI only)
    df_test = pd.read_csv(path + "test_results_binary_focal_foundation_model.csv")
    df_test = df_test[df_test["Indikasjon"] == "STEMI"]

    # Load ECGs
    X_test = load_ecg_directly(args.data_folder, df_test["jobID"], FS)
    X_test = np.moveaxis(X_test, 1, -1)
    


    for i in range(X_test.shape[0]):
        X_test[i] = bandpass_filter(X_test[i], fs = FS, lowcut=0.5, highcut=CUTOFF, order=4)
        X_test[i] = X_test[i] - np.median(X_test[i], axis=1, keepdims=True)

    

    # Align df_test with actually loaded ECGs
    df_test = df_test.reset_index(drop=True)

    # Calculate median beats
    median_beats = process_ecgs(X_test)

    # Ensure df_test matches median_beats
    df_test = df_test.iloc[:len(median_beats)].reset_index(drop=True)
    print("Median beats shape:", median_beats.shape)
    print("df_test shape:", df_test.shape)

    # ----------------------------------------------------------------------
    # APPLY LOW-PASS FILTER TO ALL MEDIAN BEATS
    # ----------------------------------------------------------------------
    #for i in range(median_beats.shape[0]):
    #    median_beats[i] = lowpass_filter(median_beats[i], fs=FS, cutoff=5)

    # ----------------------------------------------------------------------
    # BINNING BASED ON binary_prob (10 bins)
    # ----------------------------------------------------------------------
    bins = np.linspace(0, 1, BINS + 1)   # 0.0,0.1,...,1.0
    bin_labels = [f"{bins[i]:.1f}-{bins[i+1]:.1f}" for i in range(BINS)]

    df_test["prob_bin"] = pd.cut(
        df_test["binary_prob"],
        bins=bins,
        labels=bin_labels,
        include_lowest=True
    )

    # Aggregate mean median beat per bin
    bin_avg = {}
    for label in bin_labels:
        idx = df_test[df_test["prob_bin"] == label].index.values
        if len(idx) == 0:
            bin_avg[label] = None
        else:
            bin_avg[label] = np.nanmean(median_beats[idx], axis=0)

    # ----------------------------------------------------------------------
    # PLOTTING THE BINNED AVERAGE MEDIAN BEATS
    # ----------------------------------------------------------------------
    fig, axes = plt.subplots(4, 3, figsize=(15, 15))
    axes = axes.flatten()

    # 10-color gradient from coolwarm
    colors = [plt.cm.coolwarm(i) for i in np.linspace(0.0, 1.0, BINS)]

    for lead in range(12):
        ax = axes[lead]

        for i, bin_label in enumerate(bin_labels):
            beat = bin_avg[bin_label]
            if beat is None:
                continue

            ax.plot(
                beat[lead, :],
                color=colors[i],
                linewidth=2.5,
                label=bin_label
            )

        ax.set_title(LEAD_LIST[lead])
        ax.set_xlabel("Samples")
        ax.set_ylabel("Amplitude")

    handles, labels = axes[-1].get_legend_handles_labels()
    fig.legend(handles, labels, title="binary_prob bins", loc="upper right")

    plt.tight_layout(rect=[0, 0, 0.85, 1])
    plt.savefig(path + f"median_beats_{BINS}_bins_filtered_stemi2.png", dpi=300)
    print("Saved plot to:", path + f"median_beats_{BINS}_bins_filtered_stemi.png")


if __name__ == '__main__':
    run(get_parser().parse_args(sys.argv[1:]))
