import os
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
from scipy import signal
import seaborn as sns
from sklearn.metrics import (
    roc_curve, auc, precision_recall_curve,
    average_precision_score, confusion_matrix,
    ConfusionMatrixDisplay, roc_auc_score
)

# --- Core Plot Functions ---

def plot_roc(all_gt, all_pred_prob, task, fs, suffix=""):
    fpr, tpr, _ = roc_curve(all_gt, all_pred_prob)
    roc_auc = auc(fpr, tpr)

    plt.figure()
    plt.plot(fpr, tpr, label=f"ROC curve (AUC = {roc_auc:.2f})")
    plt.plot([0, 1], [0, 1], "k--")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title(f"Receiver Operating Characteristic {suffix}")
    plt.legend(loc="lower right")
    path = f"./reports/figures/foundation_model/ROC_{task}_{fs}{suffix}.png"
    plt.savefig(path)
    plt.close()
    return roc_auc, path


def plot_pr(all_gt, all_pred_prob, task, fs, suffix=""):
    precision, recall, _ = precision_recall_curve(all_gt, all_pred_prob)
    ap = average_precision_score(all_gt, all_pred_prob)

    plt.figure()
    plt.plot(recall, precision, label=f"PR curve (AP = {ap:.2f})")
    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.title(f"Precision-Recall Curve {suffix}")
    plt.legend(loc="upper right")
    path = f"./reports/figures/foundation_model/PRC_{task}_{fs}{suffix}.png"
    plt.savefig(path)
    plt.close()
    return ap, path


def plot_confusion_matrix(all_gt, all_pred_prob, task, fs, labels, title, suffix=""):
    y_pred = (all_pred_prob >= 0.5).astype(int)
    cm = confusion_matrix(all_gt, y_pred)

    disp = ConfusionMatrixDisplay(confusion_matrix=cm)
    disp.plot(cmap="Blues")
    plt.xticks([0.5, 1.5], labels[0])
    plt.yticks([0.5, 1.5], labels[1])
    plt.title(title)
    path = f"./reports/figures/foundation_model/CF_{task}_{fs}{suffix}.png"
    plt.savefig(path)
    plt.close()
    return cm, path


def plot_heatmap_cm(cm, row_labels, col_labels, task, fs, title, suffix=""):
    df_cm = pd.DataFrame(cm, index=row_labels, columns=col_labels)

    plt.figure(figsize=(6, 8))
    sns.heatmap(df_cm, annot=True, cmap="Blues", fmt="d")
    plt.title(title)
    plt.ylabel("Actual")
    plt.xlabel("Predicted")
    path = f"./reports/figures/foundation_model/CF_4x2{task}_{fs}{suffix}.png"
    plt.savefig(path)
    plt.close()
    return path




def plot_ecg_len(path):
    cnt = 0
    folder_path = "../data/npy_ecg_ahus_pandas_new/"
    ecg_len = []
    file_list = os.listdir(folder_path)
    for file in file_list[:1000]:
        shape = np.load(os.path.join(folder_path, file)).shape[0]
        print(shape)
        ecg_len.append(shape)
        cnt += 1
        print(cnt)
    ecg_len = np.asarray(ecg_len)
    print(ecg_len)
    val, count = np.unique(ecg_len, return_counts=True)
    print(val)
    print(count)
    plt.gca()
    plt.figure()
    plt.bar(x=val,height=count)
    plt.savefig("../data/ecg_plot_bar.png")



def plot_ecg():

    folder_path = "../data/npy_ecg_ahus_pandas_new/"
    switch1 = 0
    switch2 = 0
    switch3 = 0
    switch4 = 0
    for file in os.listdir(folder_path):
        ecg = np.load(os.path.join(folder_path, file))
        if (ecg.shape[0] == 2500) and (switch1 == 0):
            ecg_rsmp = signal.resample(ecg[:,0],10000)
            plt.plot(ecg_rsmp, label="2500 samples")
            print(ecg.shape)
            print(file)
            switch1 = 1
        elif (ecg.shape[0] == 10000) and (switch2 == 0):
            plt.plot(ecg[:,0], label="10000 samples")
            print(ecg.shape)
            print(file)
            switch2 = 1
        elif (ecg.shape[0] == 5500) and (switch3 == 0):
            plt.plot(ecg[:,0], label="5500 samples")
            print(ecg.shape)
            print(file)
            switch3 = 1
        elif (ecg.shape[0] == 5000) and (switch4 == 0):
            plt.plot(ecg[:,0], label="5000 samples")
            print(ecg.shape)
            print(file)
            switch4 = 1
        else:
            continue

        if (switch1 == 1) and (switch2 == 1) and (switch3 == 1) and (switch4 == 1):
            break
        else:
            continue

    plt.legend()
    plt.savefig("../data/ecg_plot.png")


def plot_12_lead_ecg(ecg_data, sampling_rate, description, title=" "):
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
    plt.title(title)

    for i in range(12):
        ax = axes[i]  # Select the i-th subplot
        ax.plot(time, ecg_data[:, i], label=leads[i])
        ax.set_ylabel(leads[i])
        ax.grid(True)
        ax.legend(loc="upper right")

    axes[-1].set_xlabel("Time (s)")
    
    plt.tight_layout()
    plt.savefig("./reports/figures/" + description + ".png")


def plot_12_lead_ecg_to_dir(ecg_data, sampling_rate, filepath, title=" "):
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
    plt.title(title)

    for i in range(12):
        ax = axes[i]  # Select the i-th subplot
        ax.plot(time, ecg_data[:, i], label=leads[i])
        ax.set_ylabel(leads[i])
        ax.grid(True)
        ax.legend(loc="upper right")

    axes[-1].set_xlabel("Time (s)")
    
    plt.tight_layout()
    plt.savefig(filepath)