import argparse
import sys
import yaml
import numpy as np
import os
import pandas as pd
import matplotlib.pyplot as plt
from scipy import signal
from tqdm import tqdm
import tensorflow as tf
from tensorflow.keras.utils import Sequence
import json
import neurokit2 as nk
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import signal
import neurokit2 as nk
from tqdm import tqdm



def ecg_intervals(ecg_signal, fs):
    """
    Compute mean ECG intervals from a single-lead ECG signal.
    
    Parameters
    ----------
    ecg_signal : 1D array
        ECG samples (single lead)
    fs : int or float
        Sampling frequency in Hz
    
    Returns
    -------
    intervals : dict
        Dictionary with mean intervals in milliseconds:
        PR_interval_mean, QRS_duration_mean, QT_interval_mean,
        P_duration_mean, PP_interval_mean, RR_interval_mean
    signals : pd.DataFrame
        Processed ECG signals including R-peaks
    delineate_signals : pd.DataFrame
        Delineation signals (P, QRS, T peaks, onsets, offsets)
    """

    intervals = {}

    # Ensure signal is numeric
    ecg_signal = np.nan_to_num(ecg_signal)

    # Skip if completely flat
    if np.all(ecg_signal == 0) or len(ecg_signal) < fs:
        return {k: np.nan for k in [
            "PR_interval_mean", "QRS_duration_mean", "QT_interval_mean",
            "P_duration_mean", "PP_interval_mean", "RR_interval_mean"
        ]}, None, None

    try:
        signals, info = nk.ecg_process(ecg_signal, sampling_rate=fs)
        delineate_signals, _ = nk.ecg_delineate(signals, info, sampling_rate=fs, method="dwt")
        # ... rest of your interval code here ...
    except Exception:
        return {k: np.nan for k in [
            "PR_interval_mean", "QRS_duration_mean", "QT_interval_mean",
            "P_duration_mean", "PP_interval_mean", "RR_interval_mean"
        ]}, None, None

    # 3. Helper function to get indices of markers
    def get_idx(arr):
        return np.where(arr == 1)[0]

    R_peaks   = get_idx(signals["ECG_R_Peaks"].values)
    R_onsets  = get_idx(delineate_signals["ECG_R_Onsets"].values)
    R_offsets = get_idx(delineate_signals["ECG_R_Offsets"].values)
    P_onsets  = get_idx(delineate_signals["ECG_P_Onsets"].values)
    P_offsets = get_idx(delineate_signals["ECG_P_Offsets"].values)
    Q_peaks   = get_idx(delineate_signals["ECG_Q_Peaks"].values)
    T_offsets = get_idx(delineate_signals["ECG_T_Offsets"].values)
    P_peaks   = get_idx(delineate_signals["ECG_P_Peaks"].values)

    # 4. Calculate intervals safely
    # PR interval = R_peak - P_onset
    if len(P_onsets) and len(R_peaks):
        n = min(len(P_onsets), len(R_peaks))
        pr_intervals = [(r - p)/fs*1000 for p, r in zip(P_onsets[:n], R_peaks[:n]) if r > p]
        intervals["PR_interval_mean"] = np.mean(pr_intervals) if pr_intervals else np.nan
    else:
        intervals["PR_interval_mean"] = np.nan

    # QRS duration = R_offset - R_onset
    if len(R_onsets) and len(R_offsets):
        n = min(len(R_onsets), len(R_offsets))
        intervals["QRS_duration_mean"] = np.mean((R_offsets[:n] - R_onsets[:n])/fs*1000)
    else:
        intervals["QRS_duration_mean"] = np.nan

    # QT interval = T_offset - Q_peak
    if len(Q_peaks) and len(T_offsets):
        n = min(len(Q_peaks), len(T_offsets))
        intervals["QT_interval_mean"] = np.mean((T_offsets[:n] - Q_peaks[:n])/fs*1000)
    else:
        intervals["QT_interval_mean"] = np.nan

    # P duration = P_offset - P_onset
    if len(P_onsets) and len(P_offsets):
        n = min(len(P_onsets), len(P_offsets))
        intervals["P_duration_mean"] = np.mean((P_offsets[:n] - P_onsets[:n])/fs*1000)
    else:
        intervals["P_duration_mean"] = np.nan

    # P–P interval = distance between consecutive P_peaks
    if len(P_peaks) > 1:
        intervals["PP_interval_mean"] = np.mean(np.diff(P_peaks)/fs*1000)
    else:
        intervals["PP_interval_mean"] = np.nan

    # R–R interval = distance between consecutive R_peaks
    if len(R_peaks) > 1:
        intervals["RR_interval_mean"] = np.mean(np.diff(R_peaks)/fs*1000)
    else:
        intervals["RR_interval_mean"] = np.nan

    return intervals, signals, delineate_signals


def load_ecg(data_folder, ecg_names, fs, name, get_ecg_measures=False):
    """
    Load ECGs, store as npy file, and return dataframe with
    filename, ECG length, and mean HR.
    """
    path = f"./data/processed/{name}_{fs}hz.npy"

    if os.path.isfile(path):
        print("Data already exists..")
    else:
        print(f"Make {name} dataset..")
        TIME = 10
        original_len = []
        new_len = []
        ecg_data = []
        records = []   # <-- now a list of dicts
        cnt = 0

        for filename in tqdm(ecg_names):
            ecg_file = np.loadtxt(os.path.join(data_folder, filename + ".csv"),
                                  delimiter=',', dtype='int16')

            # Handle 65000-length case
            if ecg_file.shape[0] == 65000:
                ecg_reshape = np.reshape(ecg_file, (-1, 13), order="A")
                plt.figure()
                plt.plot(ecg_reshape[:, 0])
                plt.savefig(f"./reports/figures/ecg_strange_example_{cnt}.png")
                ecg_reshape = ecg_reshape[:, :12]
                cnt += 1
            else:
                ecg_reshape = np.reshape(ecg_file, (-1, 12), order="A")

            original_len.append(ecg_reshape.shape[0])

            if get_ecg_measures == True:
                # Infer fs from duration
                assumed_fs = int(ecg_reshape.shape[0] / 10)

                # Extract HR from R-peaks
                _, rpeaks = nk.ecg_peaks(ecg_reshape[:, 1], sampling_rate=assumed_fs)
                ecg_rate = nk.signal_rate(rpeaks, sampling_rate=assumed_fs)
                intervals, _, _ = ecg_intervals(ecg_reshape[:, 1], fs=assumed_fs)

                mean_hr = np.mean(ecg_rate)

                # Store metadata
                records.append({   # <-- append dict to list
                    "filename": filename,
                    "ECG_len": ecg_reshape.shape[0],
                    "HR": mean_hr,
                    **intervals
                })


            else:
                records = {}                
            # Resample to target fs
            ecg_resample = signal.resample(ecg_reshape, fs * TIME, axis=0)
            new_len.append(ecg_resample.shape[0])
            ecg_data.append(ecg_resample)

        ecg_data = np.asarray(ecg_data)

        # Save processed data
        with open(path, "wb") as f:
            np.save(f, ecg_data)

        # Build dataframe
        df = pd.DataFrame(records)   # now works: list of dicts
        return df


"""
def load_ecg(data_folder, ecg_names, fs, name):

    path = "./data/processed/" + name + "_" + str(fs) + "hz.npy"
    if os.path.isfile(path):
        print("Data allready exist..")
    else:
        print("Make " + name + " dataset..")
        TIME = 10
        original_len = []
        new_len = []
        ecg_data = []
        cnt = 0
        #df = pd.read_csv(train_labels)
        for filename in tqdm(ecg_names):
            ecg_file = np.loadtxt(os.path.join(data_folder, filename + ".csv"),delimiter=',', dtype='int16')
            if ecg_file.shape[0] == 65000:
                ecg_reshape = np.reshape(ecg_file, (-1, 13), order="A")
                print(ecg_reshape.shape)
                plt.figure()
                plt.plot(ecg_reshape[:,0])
                plt.savefig(f"./reports/figures/ecg_strange_example_{cnt}.png")
                ecg_reshape = ecg_reshape[:,:12]
                print(ecg_reshape.shape)
                cnt += 1
            else:
                ecg_reshape = np.reshape(ecg_file, (-1, 12), order="A")
            original_len.append(ecg_reshape.shape[0])
            assumed_fs = int(ecg_reshape.shape[0]/10)
            _, rpeaks = nk.ecg_peaks(ecg_reshape[:,1], sampling_rate=assumed_fs) 
            peak_samples = np.where(rpeaks['ECG_R_Peaks'] == 1)[0]
            rr_samples = np.diff(peak_samples)
            rr_sec = rr_samples / assumed_fs
            hr = 60 / rr_sec  # heart rate in bpm

            #if ecg_reshape.shape[0] == 10000:
            #    ecg_reshape = ecg_reshape[:5000,:]
            ecg_resample = signal.resample(ecg_reshape, fs * TIME , axis=0)
            new_len.append(ecg_resample.shape[0])
            ecg_data.append(ecg_resample)
        ecg_data = np.asarray(ecg_data)
        print(ecg_data.shape)
        print(np.unique(original_len, return_counts=True))
        with open(path, "wb") as f:
            np.save(f, ecg_data)
"""

def load_ecg_directly(data_folder, ecg_names, fs):

    TIME = 10
    original_len = []
    new_len = []
    ecg_data = []
    cnt = 0
    #df = pd.read_csv(train_labels)
    for filename in tqdm(ecg_names):
        ecg_file = np.loadtxt(os.path.join(data_folder, filename + ".csv"),delimiter=',', dtype='int16')
        if ecg_file.shape[0] == 65000:
            ecg_reshape = np.reshape(ecg_file, (-1, 13), order="A")
            print(ecg_reshape.shape)
            ecg_reshape = ecg_reshape[:,:12]
            print(ecg_reshape.shape)
            cnt += 1
        else:
            ecg_reshape = np.reshape(ecg_file, (-1, 12), order="A")
        original_len.append(ecg_reshape.shape[0])
        ecg_resample = signal.resample(ecg_reshape, fs * TIME , axis=0)
        new_len.append(ecg_resample.shape[0])
        ecg_data.append(ecg_resample)
    ecg_data = np.asarray(ecg_data)
    return ecg_data

class BalancedBatchGeneratorBinary(Sequence):
    def __init__(self, X, y, batch_size):
        """
        Initialize the balanced batch generator for binary classification.

        Args:
            X (numpy array): Features.
            y (numpy array): Labels (binary: 0 or 1).
            batch_size (int): Batch size (must be even for balancing).
        """
        self.X = X
        self.y = y
        self.batch_size = batch_size
        if batch_size % 2 != 0:
            raise ValueError("Batch size must be even for balanced batches.")
        
        # Separate indices for each class
        self.class_0_indices = np.where(y == 0)[0]
        self.class_1_indices = np.where(y == 1)[0]
        
        # Ensure we have enough samples
        if len(self.class_0_indices) == 0 or len(self.class_1_indices) == 0:
            raise ValueError("Both classes must have samples.")
        
    def __len__(self):
        """
        Number of batches per epoch.
        """
        return len(self.y) // self.batch_size

    def __getitem__(self, index):
        """
        Generate a balanced batch of data.
        """
        # Select half batch size from each class
        half_batch = self.batch_size // 2
        class_0_indices = np.random.choice(self.class_0_indices, half_batch, replace=True)
        class_1_indices = np.random.choice(self.class_1_indices, half_batch, replace=True)

        # Combine indices and shuffle
        batch_indices = np.concatenate([class_0_indices, class_1_indices])
        np.random.shuffle(batch_indices)

        # Create batch
        X_batch = self.X[batch_indices]
        y_batch = self.y[batch_indices]

        return X_batch, y_batch

    def on_epoch_end(self):
        """
        Optional: Perform actions at the end of an epoch.
        """
        pass

class BalancedBatchGeneratorECG(tf.keras.utils.Sequence):
    def __init__(self, X, y, batch_size, augment_fn=None):
        """
        Balanced batch generator for ECG data with optional augmentation.
        Args:
            X (numpy array): Input ECG data of shape (n_samples, timesteps, channels).
            y (numpy array): Binary labels.
            batch_size (int): Batch size (must be even for balancing).
            augment_fn (callable): Augmentation function to apply to the data.
        """
        self.X = X
        self.y = y
        self.batch_size = batch_size
        if batch_size % 2 != 0:
            raise ValueError("Batch size must be even for balanced batches.")
        self.class_0_indices = np.where(y == 0)[0]
        self.class_1_indices = np.where(y == 1)[0]
        self.augment_fn = augment_fn

    def __len__(self):
        return len(self.y) // self.batch_size

    def __getitem__(self, index):
        half_batch = self.batch_size // 2

        class_0_indices = np.random.choice(
            self.class_0_indices, half_batch, replace=len(self.class_0_indices) < half_batch
        )
        class_1_indices = np.random.choice(
            self.class_1_indices, half_batch, replace=len(self.class_1_indices) < half_batch
        )

        X_batch_0 = self.X[class_0_indices]

        X_batch_1 = self.X[class_1_indices]
        X_batch_1 = self.augment_fn(X_batch_1)
        X_batch = np.concatenate([X_batch_0, X_batch_1])

        #batch_indices = np.concatenate([class_0_indices, class_1_indices])
        #np.random.shuffle(batch_indices)
        y_batch_0 = self.y[class_0_indices]
        y_batch_1 = self.y[class_1_indices]
        y_batch = np.concatenate([y_batch_0, y_batch_1])

        #X_batch = self.X[batch_indices]
        #y_batch = self.y[batch_indices]

        # Apply augmentation (if provided)
        #if self.augment_fn is not None:
        #    X_batch = self.augment_fn(X_batch)

        return X_batch, y_batch

    def on_epoch_end(self):
        self.class_0_indices = np.where(self.y == 0)[0]
        self.class_1_indices = np.where(self.y == 1)[0]


def batch_generator(generator, batch_size=32, ecg_len=5000, channels=12): 
    batch_features = np.zeros((batch_size,ecg_len, channels))
    batch_labels = np.zeros((batch_size,1)) 
    while True:
        for i in range(batch_size):
            batch_features[i], batch_labels[i] = next(generator)
        yield batch_features, batch_labels
        
def generate_data(df, data_folder,fs=500,time=10):
    while True:
        for _, row in df.iterrows():
            ecg_file = np.loadtxt(os.path.join(data_folder, row["jobID"] + ".csv"),delimiter=',', dtype='int16')
            ecg_reshape = np.reshape(ecg_file, (-1, 12), order="A")
            ecg_resample = signal.resample(ecg_reshape, fs * time , axis=0)
            y_data = int(row["label"])
            """
            y_data = np.zeros(4)
            if "label" in row and not np.isnan(row["label"]):
                y_data[int(row["label"])] = 1
            else:
                raise ValueError("Invalid label detected in row: {}".format(row))
            y_data = np.expand_dims(y_data,0)
            """
            yield ecg_resample, y_data
"""
def read_cv_file(path):
    with open(path) as f:
        d = json.load(f)
    return d
"""

def read_cv_file(file_path):
    with open(file_path, 'r', encoding='utf-8-sig') as f:
        data = json.load(f)
    return data

class ECGDataset(Dataset):
    def __init__(self, X, y, transform=None):
        """
        Args:
            X (np.ndarray): ECG signals of shape [N, T, C] or [N, C, T] or object dtype.
            y (np.ndarray): Labels of shape [N,] or [N, 1].
            transform (callable, optional): Optional transform to be applied on a sample.
        """
        self.X = X
        self.y = y
        self.transform = transform
        self.lead_order = ['I', 'II', 'III', 'aVR', 'aVL', 'aVF',
                           'V1', 'V2', 'V3', 'V4', 'V5', 'V6']
        self.n_leads = 12
        self.n_samples = 5000  # Fixed length

    def __len__(self):
        return min(len(self.X), len(self.y))

    def z_score_normalization(self, x):
        return (x - x.mean()) / (x.std() + 1e-8)

    def __getitem__(self, idx):
        x = self.X[idx]
        y = self.y[idx]

        # Handle NumPy object arrays (from DataFrames or mixed-length sequences)
        if isinstance(x, np.ndarray) and x.dtype == object:
            x = x[()]

        x = np.array(x, dtype=np.float32)  # Enforce float32
        x = np.nan_to_num(x, nan=0.0)      # Replace NaNs with zero

        # x shape can be [T, 12] or [12, T]
        if x.ndim != 2:
            raise ValueError(f"Unexpected shape: {x.shape}")

        # Make sure shape is [12, T]
        if x.shape[1] == self.n_leads:
            x = x.T  # from [T, 12] to [12, T]
        elif x.shape[0] != self.n_leads:
            raise ValueError(f"Expected 12 leads, got shape {x.shape}")

        x = self.z_score_normalization(x)
        
        # Pad or crop to fixed length
        if x.shape[1] < self.n_samples:
            x = F.pad(torch.tensor(x), (0, self.n_samples - x.shape[1]))
        else:
            x = torch.tensor(x[:, :self.n_samples])

        if self.transform:
            x = self.transform(x)

        # Handle label shape
        y = torch.tensor(y, dtype=torch.float32)
        if y.dim() == 0:
            y = y.unsqueeze(0)
        elif y.dim() == 1:
            y = y.unsqueeze(1)

        return x, y

