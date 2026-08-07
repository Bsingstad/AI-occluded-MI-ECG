import pandas as pd
import numpy as np
import psutil
from scipy import signal
import matplotlib.pyplot as plt
from src.visualization.visualize import plot_12_lead_ecg
import os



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


def load_single_ecg(path, fs):
    """
    Load ECGs and stor as npy file
    """

    TIME = 10
    original_len = []
    new_len = []
    ecg_data = []
    cnt = 0
    #df = pd.read_csv(train_labels)

    ecg_file = np.loadtxt(os.path.join(path + ".csv"), delimiter=',', dtype='int16')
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
    ecg_resample = signal.resample(ecg_reshape, fs * TIME , axis=0)
    return ecg_resample




basepath = "../../../data/ahus_ecg/dataset_JR/"

df = pd.read_csv(f"./data/interim/testdata_predictions_{TASK}.csv")
df = df[df["original_label"]==0].sort_values(by=["y_pred"], ascending=False).reset_index()
print(df.head())
print(df["jobID"][0])

for i in range(10):
    ecg_data = load_single_ecg(basepath + str(df["jobID"][i]), FS)
    plot_12_lead_ecg(ecg_data, FS, "misinterpretation/class0/prediction_score_" + str(df["y_pred"][i]))
