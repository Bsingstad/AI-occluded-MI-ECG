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


# -------------------------------------------------------------------------
# ECG PLOTTING
# -------------------------------------------------------------------------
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


# -------------------------------------------------------------------------
# MEDIAN BEAT FUNCTIONS
# -------------------------------------------------------------------------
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


# -------------------------------------------------------------------------
# FILTERS
# -------------------------------------------------------------------------
def bandpass_filter(signal_data, fs, lowcut=0.5, highcut=50, order=4):
    nyq = 0.5 * fs
    if lowcut <= 0:
        lowcut = 0.01
    if highcut >= nyq:
        highcut = nyq * 0.99
    
    b, a = butter(order, [lowcut / nyq, highcut / nyq], btype='band')

    if signal_data.ndim == 1:
        return filtfilt(b, a, signal_data)

    elif signal_data.ndim == 2:  # (leads, samples)
        filtered = np.zeros_like(signal_data)
        for i in range(signal_data.shape[0]):
            filtered[i, :] = filtfilt(b, a, signal_data[i, :])
        return filtered

    elif signal_data.ndim == 3:  # (patients, leads, samples)
        filtered = np.zeros_like(signal_data)
        for i in range(signal_data.shape[0]):
            for j in range(signal_data.shape[1]):
                filtered[i, j, :] = filtfilt(b, a, signal_data[i, j, :])
        return filtered

    else:
        raise ValueError("signal_data must be 1D, 2D, or 3D array")


def lowpass_filter(signal_data, fs, cutoff=10, order=4):
    nyq = 0.5 * fs
    if cutoff >= fs/2:
        cutoff = nyq * 0.99

    b, a = butter(order, cutoff/nyq, btype='low')

    if signal_data.ndim == 1:
        return filtfilt(b, a, signal_data)

    elif signal_data.ndim == 2:
        filtered = np.zeros_like(signal_data)
        for i in range(signal_data.shape[0]):
            filtered[i, :] = filtfilt(b, a, signal_data[i, :])
        return filtered

    else:
        raise ValueError("signal_data must be 1D or 2D array")


# -------------------------------------------------------------------------
# MAIN PIPELINE
# -------------------------------------------------------------------------
def get_parser():
    parser = argparse.ArgumentParser(description='Train model(s).')
    parser.add_argument('-d', '--data_folder', type=str, required=True)
    return parser


def run(args):
    FS = 500
    CUTOFF = 50
    LEADS = ["I","II","III","aVR","aVL","aVF","V1","V2","V3","V4","V5","V6"]
    path = "./reports/test_results/final_dataset/"

    # Load test file
    df_test = pd.read_csv(path + "test_results_binary_focal_foundation_model.csv")
    df_test = df_test[df_test["label"] == 3]



    # Keep ALL patients (STEMI + non-STEMI)
    print("Loaded:", df_test.shape)

    # Load ECGs
    X_test = load_ecg_directly(args.data_folder, df_test["jobID"], FS)
    X_test = np.moveaxis(X_test, 1, -1)       # to (patients, leads, samples)

    # Preprocess ECGs BEFORE median beat
    for i in range(X_test.shape[0]):
        # Bandpass filter
        X_test[i] = bandpass_filter(X_test[i], fs=FS, lowcut=0.5, highcut=CUTOFF, order=4)
        # ZERO-LINE (isoelectric correction)
        X_test[i] = X_test[i] - np.median(X_test[i], axis=1, keepdims=True)

    # Reset df_test indexing
    df_test = df_test.reset_index(drop=True)

    # Compute median beats
    median_beats = process_ecgs(X_test)

    # Adjust df_test if needed
    df_test = df_test.iloc[:len(median_beats)].reset_index(drop=True)

    print("Median beats shape:", median_beats.shape)
    print("df_test shape:", df_test.shape)

    # ----------------------------------------------------------------------
    # DICHOTOMIZE INTO STEMI VS NON-STEMI
    # ----------------------------------------------------------------------
    df_test.loc[df_test["Indikasjon"] != "STEMI", "label"] = "NSTEMI"
    print(df_test["Indikasjon"].value_counts())

    groups = ["NSTEMI", "STEMI"] # should be =="STEMI" or !="STEMI"

    group_avg = {}
    for group in groups:
        idx = df_test[df_test["Indikasjon"] == group].index.values
        if len(idx) == 0:
            group_avg[group] = None
        else:
            group_avg[group] = np.nanmean(median_beats[idx], axis=0)

    # ----------------------------------------------------------------------
    # PLOT
    # ----------------------------------------------------------------------
    fig, axes = plt.subplots(4, 3, figsize=(15, 15))
    axes = axes.flatten()

    colors = {"NSTEMI": "blue", "STEMI": "red"}

    for lead in range(12):
        ax = axes[lead]

        for group in groups:
            beat = group_avg[group]
            if beat is None:
                continue
            ax.plot(
                beat[lead, :],
                color=colors[group],
                linewidth=2.5,
                label=group
            )

        ax.set_title(LEADS[lead])
        ax.set_xlabel("Samples")
        ax.set_ylabel("Amplitude")

    handles, labels = axes[-1].get_legend_handles_labels()
    fig.legend(handles, labels, title="Groups", loc="upper right")

    plt.tight_layout(rect=[0, 0, 0.85, 1])
    outfile = path + f"median_beats_STEMI_vs_NSTEMI.png"
    plt.savefig(outfile, dpi=300)
    print("Saved plot to:", outfile)


if __name__ == '__main__':
    run(get_parser().parse_args(sys.argv[1:]))
