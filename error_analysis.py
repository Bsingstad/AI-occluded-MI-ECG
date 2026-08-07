import pandas as pd
import os
import numpy as np
import warnings
import shutil
from src.visualization.visualize import plot_12_lead_ecg_to_dir

FS = 500
data_folder = "/../../data/ahus_ecg/dataset_JR/"

df = pd.read_csv("./reports/test_results/final_dataset/test_results_binary_focal_foundation_model.csv", index_col=False)
df = df.iloc[:,1:]

df["binary_pred"] = (df["binary_prob"] > 0.5) * 1


print("make false negatives..")
for filename in df[(df["binary_pred"]==0)&(df["label"]==3)]["jobID"].values:
    ecg_file = np.loadtxt(os.path.join(data_folder, filename + ".csv"), delimiter=',', dtype='int16')
    try:
        ecg_file = np.reshape(ecg_file, (-1, 12), order="A")
    except:
        warnings.warn(f"Failed to reshape ECG file for jobID={filename}: {e}", RuntimeWarning)
        continue  # skip this file and move on
    plot_12_lead_ecg_to_dir(ecg_file, sampling_rate=FS, filepath="./reports/test_results/final_dataset/false_negatives/" + filename + ".png")

print("make false positives (controls)..")
for filename in df[(df["binary_pred"]==1)&(df["label"]==0)]["jobID"].values:
    ecg_file = np.loadtxt(os.path.join(data_folder, filename + ".csv"), delimiter=',', dtype='int16')
    try:
        ecg_file = np.reshape(ecg_file, (-1, 12), order="A")
    except:
        warnings.warn(f"Failed to reshape ECG file for jobID={filename}: {e}", RuntimeWarning)
        continue  # skip this file and move on
    plot_12_lead_ecg_to_dir(ecg_file, sampling_rate=FS, filepath="./reports/test_results/final_dataset/false_positives_control/" + filename + ".png")

print("make false positives (current routines)..")
for filename in df[(df["binary_pred"]==1)&(df["label"]==1)]["jobID"].values:
    ecg_file = np.loadtxt(os.path.join(data_folder, filename + ".csv"), delimiter=',', dtype='int16')
    try:
        ecg_file = np.reshape(ecg_file, (-1, 12), order="A")
    except:
        warnings.warn(f"Failed to reshape ECG file for jobID={filename}: {e}", RuntimeWarning)
        continue  # skip this file and move on
    plot_12_lead_ecg_to_dir(ecg_file, sampling_rate=FS, filepath="./reports/test_results/final_dataset/false_positives_current/" + filename + ".png")

print("make false positives (urgent)..")
for filename in df[(df["binary_pred"]==1)&(df["label"]==2)]["jobID"].values:
    ecg_file = np.loadtxt(os.path.join(data_folder, filename + ".csv"), delimiter=',', dtype='int16')
    try:
        ecg_file = np.reshape(ecg_file, (-1, 12), order="A")
    except:
        warnings.warn(f"Failed to reshape ECG file for jobID={filename}: {e}", RuntimeWarning)
        continue  # skip this file and move on
    plot_12_lead_ecg_to_dir(ecg_file, sampling_rate=FS, filepath="./reports/test_results/final_dataset/false_positives_urgent/" + filename + ".png")

