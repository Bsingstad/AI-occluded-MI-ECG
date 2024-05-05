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
