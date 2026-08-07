import os
import yaml
from tqdm import tqdm
import pandas as pd
import numpy as np
import tensorflow as tf
from scipy import signal
import neurokit2 as nk
from src.visualization.visualize import plot_12_lead_ecg


def exclude_flat_ecgs(X,y):  
    no_signal = []
    cnt = 0
    for i in X:
        if np.all(i==0):
            no_signal.append(1)
            #plot_12_lead_ecg(i, sampling_rate=100, description=f"flat_signals/low_volt_{cnt}")
            cnt += 1
        else:
            no_signal.append(0)
    no_signal = np.asarray(no_signal)
    
    return X[np.where(no_signal == 0)[0]], y.iloc[np.where(no_signal == 0)[0]]


def process_ecg_signals(ecg_signals, sampling_rate=100, name="train"):
    """
    Process a list of 12-lead ECGs by evaluating the signal quality for each lead/channel
    and replacing low-quality signals with zero-padded signals.

    Parameters:
    - ecg_signals: list of 2D numpy arrays, where each array represents a 12-lead ECG
      (shape: [number_of_samples, 12])
    - sampling_rate: Sampling rate of the ECG signals (default: 1000 Hz)

    Returns:
    - processed_ecg_signals: list of 2D numpy arrays with low-quality channels replaced by zeros
    """

    path = "./data/processed/signal_quality_checked_" + name + "_" + str(sampling_rate) + "hz.npy"
    if os.path.isfile(path):
        print("Data allready exist..")
        return np.load(path)

    else:
        processed_ecg_signals = []

        for ecg in tqdm(ecg_signals):
            # Initialize an array to store the processed ECG
            processed_ecg = np.copy(ecg)

            for lead_index in range(ecg.shape[1]):  # Iterate through each channel/lead
                lead_signal = ecg[:, lead_index]

                # Clean the signal using NeuroKit
                ecg_cleaned = nk.ecg_clean(lead_signal, sampling_rate=sampling_rate)

                # Compute signal quality for the lead
                signal_quality = nk.ecg_quality(ecg_cleaned, sampling_rate=sampling_rate, method='zhao2018', approach="simple")

                # Replace the lead with zeros if quality is 0.5 or less
                if signal_quality == "Unnacceptable":
                    processed_ecg[:, lead_index] = np.zeros_like(lead_signal)

            # Append the processed ECG to the results list
            processed_ecg_signals.append(processed_ecg)
        with open(path, "wb") as f:
            np.save(f, np.asarray(processed_ecg_signals))

    return np.asarray(processed_ecg_signals)

def balance_classes_simple(X, y):
    # Find the indices of each class
    indices_1 = np.where(y == 1)[0]
    indices_0 = np.where(y == 0)[0]
    
    # Randomly select as many 0s as there are 1s
    np.random.seed(42)  # For reproducibility
    selected_0_indices = np.random.choice(indices_0, size=len(indices_1), replace=False)
    
    # Combine the selected indices
    balanced_indices = np.concatenate([indices_1, selected_0_indices])
    
    # Shuffle the indices
    np.random.shuffle(balanced_indices)
    
    # Subset the data
    X_balanced = X[balanced_indices]
    y_balanced = y[balanced_indices]
    
    return X_balanced, y_balanced


def read_label_file(path, verbose=1):
    labels = pd.read_csv(path, sep=",")
    if verbose == 1:
        print("Number of annotated ECGs in label file: ", len(labels))

    #if "jobID" in labels.columns:
    #    labels = labels.rename(columns={"jobID":"jobID_JR"})

    return labels

def ecg_id_to_df(ecg_files_path):
    return pd.DataFrame({"jobID_JR":[i.strip(".npy") for i in os.listdir(ecg_files_path)]})

def merge_labels_and_ecg_id(labels ,df_ecg_id, verbose=1):
    MERGE_ID = "jobID_JR"
    data = pd.merge(labels ,df_ecg_id, on=MERGE_ID)
    if verbose == 1:
        print("Number of annotated ECGs matched with ECG ids in directory: ", len(data))
    return data

def inclusion_exclusion(data, task):
    if task == "task1":
        data = data[(data["label"] == 3) | (data["label"] == 0)]
    elif task == "task2":
        data = data[(data["label"] == 3) | (data["label"] == 2) | (data["label"] == 0)]
    else:
        pass
    return data


def inclusion_exclusion_new(features, job_id, labels, task):
    if task == "task1":
        features = features[(labels["label"] == 3) | (labels["label"] == 0)]
        job_id = job_id[(labels["label"] == 3) | (labels["label"] == 0)]
        labels = labels[(labels["label"] == 3) | (labels["label"] == 0)]

    elif task == "task2":
        features = features[(labels["label"] == 3) | (labels["label"] == 2) | (labels["label"] == 0)]
        job_id = job_id[(labels["label"] == 3) | (labels["label"] == 2) | (labels["label"] == 0)]
        labels = labels[(labels["label"] == 3) | (labels["label"] == 2) | (labels["label"] == 0)]
    else:
        pass
    return features, job_id, labels



def preprocess_labels(y_data, task):
    """
    Preprocess labels according to task type.
    For task4: convert labels (0,1,2,3) to CORAL ordinal targets (multi-hot).
    """
    y_data = np.array(y_data, copy=True)

    if task == "task1":
        y_data[y_data == 3] = 1

    elif task == "task2":
        y_data[(y_data == 2) | (y_data == 3)] = 1

    elif task == "task3":
        y_data[(y_data == 1) | (y_data == 2) | (y_data == 3)] = 1

    elif task == "task6":
        y_data[(y_data == 1) | (y_data == 2)] = 0
        y_data[y_data == 3] = 1
    """
    elif task == "task4":
        # CORAL ordinal encoding for 4 classes (0,1,2,3)
        n_classes = 4
        coral_labels = np.zeros((len(y_data), n_classes - 1), dtype=np.float32)
        for i, label in enumerate(y_data):
            # mark all thresholds <= label as 1
            coral_labels[i, :label] = 1
        y_data = coral_labels
    """

    # else, return unchanged
    return y_data



def read_config_file(config_path):
    with open(config_path) as file:
        config = yaml.safe_load(file)
    return config

def load_data(file_path, files_and_labels, label_name="label"):
    data = np.zeros((files_and_labels.shape[0],1000,12), dtype='int16')
    labels = []
    cnt = 0
    for _, row in tqdm(files_and_labels.iterrows()):
        ecg = np.load(os.path.join(file_path, row["jobID_JR"] + ".npy"))
        if np.all(np.isnan(ecg)):
            ecg = np.zeros((1000,12))
            y = 0
        else:
            y = row[label_name]
        data[cnt,:,:] = ecg
        labels.append(y)
        cnt += 1
    return data, np.asarray(labels)

def read_data_shape(file_path, files_and_labels):
    ecg_shape = []
    zero_array = []
    cnt = 0
    for _, row in tqdm(files_and_labels.iterrows()):
        ecg = np.load(os.path.join(file_path, row["jobID_JR"] + ".npy"))
        zero_array.append((ecg == 0).all())
        ecg_shape.append(ecg.shape[0])
    files_and_labels["shape"] = np.asarray(ecg_shape)
    files_and_labels["zero"] = np.asarray(zero_array)
    return files_and_labels

def parse_csv(filename, label):
    def load_and_process(file_path):
        data_folder = "../../../data/ahus_ecg/dataset_JR/"
        FS = 250
        TIME = 10
        
        # Convert byte strings to normal strings for compatibility
        file_path = file_path.numpy().decode("utf-8")
        
        ecg_file = np.loadtxt(os.path.join(data_folder, file_path + ".csv"), delimiter=',', dtype='int16')
        if ecg_file.shape[0] == 65000:
            ecg_reshape = np.reshape(ecg_file, (-1, 13), order="A")
            ecg_reshape = ecg_reshape[:, :12]
        else:
            ecg_reshape = np.reshape(ecg_file, (-1, 12), order="A")
        
        ecg_resample = signal.resample(ecg_reshape, FS * TIME, axis=0)
        return ecg_resample
    
    # Use tf.py_function to handle the non-TensorFlow operations
    result = tf.py_function(
        func=load_and_process,
        inp=[filename],
        Tout=[tf.float32]
    )
    
    # One-hot encode the label
    label = tf.one_hot(label, depth=4)  # Assuming 4 classes
    return tf.squeeze(result, axis=0), label