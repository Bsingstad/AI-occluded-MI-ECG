import os
import numpy as np
import pandas as pd
import tensorflow as tf
from scipy import signal
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from datetime import date
import coral_ordinal as coral
from sklearn.metrics import roc_auc_score, confusion_matrix
from tqdm import tqdm
import json
from sklearn.model_selection import StratifiedKFold
from src.visualization.visualize_tuning import extract_trial_data_safe


def get_formatted_date():
    today = date.today()
    formatted_date = today.strftime("%d%m%y")
    return formatted_date
    

def load_data(file_path, files_and_labels, label_name="label"):
    data = np.zeros((files_and_labels.shape[0],1000,12), dtype='uint8')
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


def get_best_hyperparameters(path, task, config_file):
    hp_results_folders = os.listdir(path + task)
    trial_data_list_safe = []
    for trial_folder in [f for f in hp_results_folders if f.startswith('trial_')]:
        trial_path = os.path.join(path, task, trial_folder)
        trial_data_list_safe.append(extract_trial_data_safe(trial_path))

    df_trial_data = pd.DataFrame(trial_data_list_safe)
    config_file["hyperparams"]["Depth"] = df_trial_data.loc[df_trial_data["score"].idxmax()]["depth"].astype(int)
    config_file["hyperparams"]["UseResidual"] = df_trial_data.loc[df_trial_data["score"].idxmax()]["use_residual"].astype(bool)
    config_file["hyperparams"]["LRinit"] = df_trial_data.loc[df_trial_data["score"].idxmax()]["learning_rate"]
    #config_file["hyperparams"]["KernelSize"] = df_trial_data.loc[df_trial_data["score"].idxmax()]["kernel_size"].astype(int)
    config_file["hyperparams"]["KernelSize"] = 50 # hardkodet for testing
    config_file["hyperparams"]["BottleneckSize"] = df_trial_data.loc[df_trial_data["score"].idxmax()]["bottleneck_size"].astype(int)
    config_file["hyperparams"]["NbFilters"] = df_trial_data.loc[df_trial_data["score"].idxmax()]["nb_filters"].astype(int)    
    return config_file