import os
import shutil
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

from src.models.utils import *
from src.models.model import build_inception_model

def run_training(X_train, y_train, X_val, y_val, task, config):
    """
    TASK = "Task1"
    BATCH_SIZE = 32
    EPOCHS = 50
    LEARNING_RATE = 0.0001
    NUM_FOLDS = 5
    file_path = "../data/npy_ecg_ahus_100hz/"
    """
    
    temp_model_folder = "./temp_model_folder/"

    #early_stop = tf.keras.callbacks.EarlyStopping(monitor="val_AUROC", mode="max", patience=6, verbose=1, restore_best_weights=True)
    #lr_red = tf.keras.callbacks.ReduceLROnPlateau(monitor="val_AUROC", mode="max", factor=0.1, patience=3, min_lr=1e-9, verbose=1)
    os.makedirs(temp_model_folder, exist_ok=True)
    
    print("Training data:")
    print("--------------")
    print("X_train shape: ", X_train.shape)
    print("y_train shape: ", y_train.shape)
    print("##############################")
    print("Validation data:")
    print("----------------")
    print("y_val shape: ", y_val.shape)
    print("y_train unique: ", np.unique(y_train, return_counts=True))
    #y_train_ohe = tf.keras.utils.to_categorical(y_train)
    #y_val_ohe = tf.keras.utils.to_categorical(y_val)
    my_callbacks = []

    if config["hyperparams"]["Classification"] == "ordinal":
        monitor_mode = "min"
        monitor_variable = "val_loss"
    else:
        monitor_variable = "val_AUROC"
        monitor_mode = "max"

    if config["hyperparams"]["EarlyStop"] == True:
        my_callbacks.append(tf.keras.callbacks.EarlyStopping(monitor=monitor_variable, mode=monitor_mode, patience=6, verbose=1, restore_best_weights=True))
    if config["hyperparams"]["ModelCheckpoint"] == True:
        my_callbacks.append(tf.keras.callbacks.ModelCheckpoint(temp_model_folder + "model_weights.h5", monitor=monitor_variable, mode=monitor_mode, save_best_only=True, verbose=1))
    if config["hyperparams"]["ReduceLr"] == True:
        my_callbacks.append(tf.keras.callbacks.ReduceLROnPlateau(monitor=monitor_variable, mode=monitor_mode, factor=0.1, patience=3, min_lr=1e-9, verbose=1))


    if len(y_train.shape) == 1:
        num_classes = 1
    else:
        num_classes = y_train.shape[1]

    csv_logger = tf.keras.callbacks.CSVLogger("./reports/logs/" + task + "_trainig.csv")
    my_callbacks.append(csv_logger)
    model = build_inception_model(input_shape = (config["model"]["ecg_len"],config["model"]["ecg_leads"]), num_classes=num_classes, clf=config["hyperparams"]["Classification"],
                                 depth=config["hyperparams"]["Depth"], use_residual=config["hyperparams"]["UseResidual"], lr_init = config["hyperparams"]["LRinit"], 
                                 kernel_size=config["hyperparams"]["KernelSize"], bottleneck_size=config["hyperparams"]["BottleneckSize"], nb_filters=config["hyperparams"]["NbFilters"])
    
    history = model.fit(x = X_train,y=y_train, epochs=config["hyperparams"]["Epochs"], steps_per_epoch=X_train.shape[0]/config["hyperparams"]["BatchSize"],
                        validation_data=(X_val,y_val), validation_steps=X_val.shape[0]/config["hyperparams"]["BatchSize"], 
                        callbacks=my_callbacks, verbose=1)
    
    if config["hyperparams"]["ModelCheckpoint"] == True:
        model.load_weights(temp_model_folder + "model_weights.h5")

    shutil.rmtree(temp_model_folder)

    return model, history
