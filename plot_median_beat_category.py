# Import the necessary libraries 
import os
import numpy as np
import matplotlib.pyplot as plt
from scipy import signal
from tqdm import tqdm
import pandas as pd
import seaborn as sns
import tensorflow as tf
from tensorflow import keras
from scipy.io import loadmat
from keras.preprocessing.sequence import pad_sequences
import neurokit2 as nk
import argparse
import sys

from src.data.ecg.preprocess import read_label_file
from src.data.ecg.load_data import load_ecg_directly


def plot_12_lead_ecg(ecg_data, sampling_rate, description):
    """
    Plots a 12-lead ECG.

    Parameters:
        ecg_data: np.ndarray
            ECG data array of shape (n_samples, n_channels). Each channel corresponds to a lead.
        sampling_rate: int
            Sampling rate of the ECG data (in Hz).
    """
    leads = ["I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6"]

    # Check if data matches expected dimensions
    if ecg_data.shape[1] != 12:
        raise ValueError("Expected 12 channels for 12-lead ECG data.")

    n_samples = ecg_data.shape[0]
    time = np.arange(n_samples) / sampling_rate

    fig, axes = plt.subplots(12, 1, figsize=(10, 15), sharex=True)

    for i in range(12):
        ax = axes[i]  # Select the i-th subplot
        ax.plot(time, ecg_data[:, i], label=leads[i])
        ax.set_ylabel(leads[i])
        ax.grid(True)
        ax.legend(loc="upper right")

    axes[-1].set_xlabel("Time (s)")
    plt.tight_layout()
    plt.savefig("./reports/figures/" + description + ".png")

def resample_beats(beats):
    rsmp_beats=[]
    for i in beats:
        i = np.asarray(i)

        #i = i[~np.isnan(i)]
        f = signal.resample(i, 250)
        rsmp_beats.append(f)
    rsmp_beats = np.asarray(rsmp_beats)
    return rsmp_beats

def median_beat(beat_dict):
    beats = []
    for i in beat_dict.values():
        #print(i['Signal'])
        beats.append(i['Signal'])
    beats = np.asarray(beats)
    rsmp_beats = resample_beats(beats)
    med_beat = np.nanmedian(rsmp_beats,axis=0)
    return med_beat

def process_ecgs(raw_ecg, sampling_rate):    
    processed_ecgs=[]
    for i in tqdm(range(len(raw_ecg))):
        leadII = raw_ecg[i][1]
        leadII_clean = nk.ecg_clean(leadII, sampling_rate=sampling_rate, method="neurokit")
        r_peaks = nk.ecg_findpeaks(leadII_clean, sampling_rate=sampling_rate, method="neurokit", show=False)
        twelve_leads = []
        for j in raw_ecg[i]:
            try:
                beats = nk.ecg_segment(j, rpeaks=r_peaks['ECG_R_Peaks'], sampling_rate=sampling_rate, show=False)
                med_beat = median_beat(beats)
                twelve_leads.append(med_beat)
            except:
                beats = np.ones(250)*np.nan
                twelve_leads.append(beats)
        #twelve_leads = np.asarray(twelve_leads)
        processed_ecgs.append(twelve_leads)
    processed_ecgs = np.asarray(processed_ecgs)
    return processed_ecgs



# Parse arguments.
def get_parser():
    description = 'Train model(s).'
    parser = argparse.ArgumentParser(description=description)
    #parser.add_argument('-t', '--test_labels', type=str, required=True)
    parser.add_argument('-d', '--data_folder', type=str, required=True)
    return parser

# Run the code.
def run():
    FS = 100

    #delete following lines
    ecg_path = "../../../data/ahus_ecg/dataset_JR/"
    path = "./AI-occluded-MI-ECG/data/interim/"
    df = pd.read_csv(path + "ecg_gcp_analysis.csv")
    df = df[df["Indikasjon"]=="STEMI"]
    df = df[(df["Indikasjon"]=="STEMI") & (df["ekg_til_prosedyre_min"]>120) &(df["binary_prob"]<0.2)] 
    #df_test = df_test[df_test["Indikasjon"]=="STEMI"]


    X_test = load_ecg_directly(ecg_path, df["jobID"], FS)
    X_test = np.moveaxis(X_test, 1, -1)
    median_beats = process_ecgs(X_test, sampling_rate=FS)
    
    print(median_beats[0])

    print(median_beats.shape)

    fig, axes = plt.subplots(3, 4, figsize=(15, 10))
    axes = axes.flatten()  # Flatten to make it easier to iterate

    # Iterate over the 12 plots
    for i in range(12):
        ax = axes[i]  # Current subplot
        for j in range(median_beats.shape[0]):  # Iterate over 155 lines
            ax.plot(median_beats[j, i, :], "k", lw=0.1)  # Plot each line with some transparency
        ax.set_title(f"Plot {i+1}")
        ax.set_xlabel("X-axis")
        ax.set_ylabel("Y-axis")

    # Adjust layout to prevent overlap
    plt.savefig(path + "median_beats_stemi_test.png")






if __name__ == '__main__':
    run()