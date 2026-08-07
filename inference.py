import argparse
import sys
import yaml
from sklearn.model_selection import train_test_split
import pandas as pd
import numpy as np
from tqdm import tqdm
import tensorflow as tf
import seaborn as sns
from src.models.utils import *
from src.models.model import build_inception_model, build_convNeXt_model
import matplotlib.pyplot as plt
import os
import coral_ordinal as coral
from scipy import signal
import shutil
from src.models.model import *
from src.models.utils import get_best_hyperparameters
from src.models.train_model import run_training
from src.data.ecg.preprocess import read_label_file, ecg_id_to_df, merge_labels_and_ecg_id, inclusion_exclusion,inclusion_exclusion_new, read_config_file, load_data, preprocess_labels, parse_csv
from src.data.ecg.load_data import load_ecg
from src.data.ecg.augmentation import create_ecg_dataloader
import psutil
import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve, auc
from sklearn.preprocessing import StandardScaler
import pickle
from scipy.signal import iirnotch, filtfilt, freqz

os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'  # Suppress warnings and info messages


from sklearn.metrics import precision_score, recall_score, confusion_matrix

from scipy.signal import butter, filtfilt

def scale_signals(X_train, X_validation, scaler_path):
    # Standardize data such that mean 0 and variance 1
    ss = StandardScaler()
    ss.fit(np.vstack(X_train).flatten()[:,np.newaxis].astype(float))
    
    # Save Standardizer data
    with open(scaler_path + ".pkl", 'wb') as ss_file:
        pickle.dump(ss, ss_file)

    return apply_standardizer(X_train, ss), apply_standardizer(X_validation, ss)

def apply_standardizer(X, ss):
    X_tmp = []
    for x in X:
        x_shape = x.shape
        X_tmp.append(ss.transform(x.flatten()[:,np.newaxis]).reshape(x_shape))
    X_tmp = np.array(X_tmp)
    return X_tmp

def remove_baseline_wander(ecgs, fs=100, cutoff=0.5, order=5):
    """
    Remove baseline wander from ECG signals.
    
    Parameters:
    - ecgs: NumPy array of shape (n, s, c), the ECG data.
    - fs: Sampling frequency (Hz).
    - cutoff: High-pass filter cutoff frequency (Hz).
    - order: Order of the Butterworth filter.
    
    Returns:
    - filtered_ecgs: NumPy array of the same shape as input with baseline wander removed.
    """
    # Design a Butterworth high-pass filter
    nyquist = 0.5 * fs
    normal_cutoff = cutoff / nyquist
    b, a = butter(order, normal_cutoff, btype='high', analog=False)
    
    # Initialize filtered_ecgs array
    filtered_ecgs = np.zeros_like(ecgs)
    
    # Apply the filter to each ECG signal in each channel
    for i in range(ecgs.shape[0]):
        for j in range(ecgs.shape[2]):
            filtered_ecgs[i, :, j] = filtfilt(b, a, ecgs[i, :, j])
    
    return filtered_ecgs

def notch_filter(ecg_data, fs=100, f0=50, Q=30.0):
    """
    Apply a 50 Hz notch filter to ECG signals.

    Parameters:
    ecg_data (numpy.ndarray): Input ECG data with shape (number of signals, signal length, channels).
    fs (float): Sampling frequency in Hz.
    f0 (float): Frequency to be removed (notch frequency) in Hz.
    Q (float): Quality factor of the notch filter.

    Returns:
    numpy.ndarray: Filtered ECG data with the same shape as the input.
    """
    # Design the notch filter
    b, a = iirnotch(f0, Q, fs)

    # Apply the filter to each signal and channel
    filtered_data = np.zeros_like(ecg_data)
    for i in range(ecg_data.shape[0]):  # Loop over signals
        for j in range(ecg_data.shape[2]):  # Loop over channels
            filtered_data[i, :, j] = filtfilt(b, a, ecg_data[i, :, j])

    return filtered_data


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


# Assuming you have true labels (y_true) and predicted probabilities (y_pred_probs)
# Convert predicted probabilities to class predictions
def compute_metrics(y_true, y_pred_probs, class_index):
    # Get predictions as class indices
    y_pred = np.argmax(y_pred_probs, axis=1)
    y_true = np.argmax(y_true, axis=1)
    
    # Calculate precision and recall (sensitivity) for the specific class
    precision = precision_score(y_true, y_pred, labels=[class_index], average='macro')
    sensitivity = recall_score(y_true, y_pred, labels=[class_index], average='macro')
    
    # Calculate specificity
    cm = confusion_matrix(y_true, y_pred, labels=np.unique(y_true))
    true_negatives = np.sum(cm) - (np.sum(cm[class_index, :]) + np.sum(cm[:, class_index]) - cm[class_index, class_index])
    false_positives = np.sum(cm[:, class_index]) - cm[class_index, class_index]
    specificity = true_negatives / (true_negatives + false_positives)

    return precision, sensitivity, specificity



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

# Parse arguments.
def get_parser():
    description = 'Train model(s).'
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument('-t', '--test_labels', type=str, required=True)
    parser.add_argument('-d', '--data_folder', type=str, required=True)
    return parser

# Run the code.
def run(args):

    print("Free mem: ", psutil.virtual_memory())

    EPOCHS = 50
    BS = 64
    MONITOR_METRIC = "val_AUPRC"
    MONITOR_MODE = "max"
    RMV_BLW = False
    STD_SCALE = False
    NOTCH_FILTER = False
    DEPTH = 6
    USE_RESIDUAL = True
    LR_INIT = 0.001
    KERNEL_SIZE = 40
    PARALLEL_BLOCKS = 4
    BOTTLENECK_SIZE = 32
    NB_FILTERS = 32
    FS = 100
    TASK = "task1"
    LR_SCHEDULE = False

    ECG_SAMPLE_PLOT = 102

    model_str = f"basic_{FS}Hz_inception_blocks_{PARALLEL_BLOCKS}_{TASK}_depth_{DEPTH}_bsize_{BS}_lr_schedule_{str(LR_SCHEDULE)}"



    train_name = "train_ecgs"
    test_name = "test_ecgs"

    ecg_len = int(FS *10)
    train_path = "./data/processed/" + train_name + "_" + str(FS) + "hz.npy"
    test_path = "./data/processed/" + test_name + "_" + str(FS) + "hz.npy"
    if ((TASK == "task4") | (TASK == "task5")):
        num_classes = 4
    else:
        num_classes = 1


    df_test = read_label_file(args.test_labels)

    if FS == 500:
      pass


    elif FS == 1000:
      pass


    elif FS == 100:    
        load_ecg(args.data_folder, df_test["jobID"], FS, name=test_name)

        #X_train = np.load(train_path)
        X_test = np.load(test_path)

        print(X_test.shape)
        print(df_test.shape)

        #X_test = np.load(test_path)
        df_test["original_label"] = df_test["label"]
        #X_test, df_test = inclusion_exclusion_new(X_test, df_test, TASK)
  
        plot_12_lead_ecg(X_test[ECG_SAMPLE_PLOT,:,:], sampling_rate=FS, description="before_preprocessing_testdata")

        if RMV_BLW == True:
            print("Removing baseline wander..")
            X_test = remove_baseline_wander(X_test, fs = FS)
            plot_12_lead_ecg(X_test[ECG_SAMPLE_PLOT,:,:], sampling_rate=FS, description="baseline_removal_testdata")
        
        if NOTCH_FILTER == True:
            print("Applying notch filter..")
            X_test = notch_filter(X_test)
            plot_12_lead_ecg(X_test[ECG_SAMPLE_PLOT,:,:], sampling_rate=FS, description="notch_filter_testdata")

        if STD_SCALE == True:
            print("Applying standard scaler..")
            #X_train, X_val = scale_signals(X_train, X_val, "./models/scaler/" + model_str)
            #plot_12_lead_ecg(X_test[ECG_SAMPLE_PLOT,:,:], sampling_rate=FS, description="std_scale_testdata")



        y_test = df_test["label"]
        y_test = preprocess_labels(y_test, TASK)

        
        print(X_test.shape)
        print(y_test.shape)

        print("Klasser test :",np.unique(y_test, return_counts=True))

        #model = build_inception_model(input_shape = (ecg_len,12), num_classes=num_classes, clf=TASK, use_residual=USE_RESIDUAL, 
        #        lr_init = LR_INIT, kernel_size=KERNEL_SIZE, bottleneck_size=BOTTLENECK_SIZE, nb_filters=NB_FILTERS)
        model = build_inception_model(input_shape = (ecg_len,12), num_classes=num_classes, clf=TASK, use_residual=USE_RESIDUAL, 
            lr_init = LR_INIT, kernel_size=KERNEL_SIZE, bottleneck_size=BOTTLENECK_SIZE, nb_filters=NB_FILTERS, parallel_b=PARALLEL_BLOCKS)


        #model.load_weights("./temp_train/" + model_str + ".weights.h5")
        model.load_weights("./models/" + model_str + ".weights.h5")
        #model.load_weights("./models/" + model_str + ".weights.h5")
        y_pred_probs = model.predict(X_test)
        
        print(y_pred_probs)
        if ((TASK == "task4") | (TASK == "task5")):
            y_test = tf.keras.utils.to_categorical(y_test)
            if TASK == "task4":
                y_pred_probs = coral.ordinal_softmax(y_pred_probs)

            df_test[["pred_class1", "pred_class2", "pred_class3", "pred_class4"]] = np.asarray(y_pred_probs)
            df_test.to_csv(f"./data/interim/testdata_predictions_{TASK}.csv", index=False)
            fpr = {}
            tpr = {}
            roc_auc = {}
            classes = [0, 1, 2, 3]

            for i in range(len(classes)):
                fpr[i], tpr[i], _ = roc_curve(y_test[:, i], y_pred_probs[:, i])
                roc_auc[i] = auc(fpr[i], tpr[i])
            print(roc_auc)

            # Step 7: Plot the ROC curve for each class
            plt.figure(figsize=(10, 8))
            for i in range(len(classes)):
                plt.plot(fpr[i], tpr[i], label=f'Class {i+1} (AUC = {roc_auc[i]:.2f})')

            plt.plot([0, 1], [0, 1], 'k--', label='Random Guess')
            plt.xlabel('False Positive Rate')
            plt.ylabel('True Positive Rate')
            plt.title('Receiver Operating Characteristic (ROC) Curves for Multi-class')
            plt.legend(loc='lower right')
            plt.savefig(f"./reports/figures/" + model_str + ".png")
            plt.show()


        else:
            pass
            """
            df_test["y_pred"] = y_pred_probs
            df_test.to_csv(f"./data/interim/testdata_predictions_{TASK}.csv", index=False)
            # Step 5: Compute ROC curve and AUC
            fpr, tpr, thresholds = roc_curve(y_test, y_pred_probs)
            roc_auc = auc(fpr, tpr)
            print(roc_auc)

            # Step 6: Plot the ROC curve
            plt.figure(figsize=(8, 6))
            plt.plot(fpr, tpr, label=f'ROC Curve (AUC = {roc_auc:.2f})')
            plt.plot([0, 1], [0, 1], 'k--', label='Random Guess')
            plt.xlabel('False Positive Rate')
            plt.ylabel('True Positive Rate')
            plt.title('Receiver Operating Characteristic (ROC) Curve')
            plt.legend(loc='lower right')
            plt.savefig(f"./reports/figures/" + model_str + ".png")
            plt.show()

            plt.figure(figsize=(4,3))
            sns.kdeplot(data=df_test, x="y_pred", hue="original_label", common_norm=False, palette=sns.color_palette("tab10"))
            plt.xlim(0,1)
            legend_labels = ['class1', 'class2', 'class3', 'class4']
            plt.legend(title="Classes", labels=legend_labels, loc='best', fontsize=10, title_fontsize=12)
            plt.savefig(f"./reports/figures/" + model_str + "proba_class_plot.png",bbox_inches='tight')
            # Step 6: Compute ROC curve and AUC for each class
            """


if __name__ == '__main__':
    run(get_parser().parse_args(sys.argv[1:]))
