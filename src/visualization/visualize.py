import os
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
from scipy import signal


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