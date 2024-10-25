import os
import yaml
from tqdm import tqdm
import pandas as pd
import numpy as np


def read_label_file(path, verbose=1):
    labels = pd.read_csv(path, sep=",")
    if verbose == 1:
        print("Number of annotated ECGs in label file: ", len(labels))

    if "jobID" in labels.columns:
        labels = labels.rename(columns={"jobID":"jobID_JR"})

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
        data = data
    return data

def preprocess_labels(y_data, task):
    if task == "task1":
        y_data[(y_data == 3)] = 1
    elif task == "task2":
        y_data[(y_data == 2)] = 1
        y_data[(y_data == 3)] = 1
    elif task == "task3":
        y_data[(y_data == 1)] = 1
        y_data[(y_data == 2)] = 1 
        y_data[(y_data == 3)] = 1
    elif task == "task6":
        y_data[(y_data == 1)] = 0
        y_data[(y_data == 2)] = 0
        y_data[(y_data == 3)] = 1
    else:
        y_data = y_data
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