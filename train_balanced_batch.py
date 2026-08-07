import argparse
import sys
import yaml
from sklearn.model_selection import train_test_split
import pandas as pd
import numpy as np
from tqdm import tqdm
import tensorflow as tf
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
from src.data.ecg.load_data import load_ecg, BalancedBatchGeneratorECG, BalancedBatchGeneratorBinary, batch_generator, generate_data, read_cv_file
from src.data.ecg.augmentation import scheduler, normalize_ecg, create_ecg_dataloader, random_shift_ecg_numpy, augment_ecg_batch, add_noise, remove_baseline_wander, scale_signals, notch_filter
from src.visualization.visualize import plot_12_lead_ecg
from src.data.labels.metrics import compute_metrics
import psutil
import json
from sklearn.metrics import precision_score, recall_score, confusion_matrix

os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'  # Suppress warnings and info messages


# Parse arguments.
def get_parser():
    description = 'Train model(s).'
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument('-l', '--train_labels', type=str, required=True)
    parser.add_argument('-t', '--test_labels', type=str, required=True)
    parser.add_argument('-c', '--cv_files', type=str, required=True)
    parser.add_argument('-d', '--data_folder', type=str, required=True)
    return parser

# Run the code.
def run(args):

    print("Free mem: ", psutil.virtual_memory())
    EPOCHS = 15
    BS = 64
    MONITOR_METRIC = "val_AUROC"
    MONITOR_MODE = "max"
    RMV_BLW = False
    STD_SCALE = False
    NOTCH_FILTER = False
    DEPTH = 6
    USE_RESIDUAL = True
    LR_INIT = 0.001
    KERNEL_SIZE = 40
    BOTTLENECK_SIZE = 32
    NB_FILTERS = 32
    FS = 100
    TASK = "task2"

    ECG_SAMPLE_PLOT = 102

    model_str = f"balanced_batch_{FS}Hz_inception_{TASK}_depth_{DEPTH}_bsize_{BS}"

    
    train_name = "train_ecgs"
    test_name = "test_ecgs"
    
    ecg_len = int(FS *10)
    train_path = "./data/processed/" + train_name + "_" + str(FS) + "hz.npy"
    test_path = "./data/processed/" + test_name + "_" + str(FS) + "hz.npy"
    aug="augementation"

    df_dev = read_label_file(args.train_labels)
    df_test = read_label_file(args.test_labels)
    cv_split = read_cv_file(args.cv_files)


    #print(cv_split["Fold_1"]["Train"])
    df_train = df_dev.iloc[cv_split["Fold_1"]["Train"]]
    df_val = df_dev.iloc[cv_split["Fold_1"]["Val"]]


    
    # Set memory limit for GPU
    gpus = tf.config.list_physical_devices('GPU')
    if gpus:
        try:
            tf.config.experimental.set_virtual_device_configuration(
                gpus[0],
                [tf.config.experimental.VirtualDeviceConfiguration(memory_limit=12240)]  # 10 GB, adjust as needed
            )
        except RuntimeError as e:
            print(e)


    load_ecg(args.data_folder, df_dev["jobID"], FS, name=train_name)
    #load_ecg(args.data_folder, df_test["jobID"], FS, name=test_name)

    X_dev = np.load(train_path)
    #X_test = np.load(test_path)

    X_train = X_dev[cv_split["Fold_1"]["Train"]]
    X_val = X_dev[cv_split["Fold_1"]["Val"]]


    print(f"Total number of ECGs in train set: {X_train.shape[0]}")
    print(f"Total number of ECGs in val set: {X_val.shape[0]}")
    #print(f"Total number of ECGs in test set: {X_test.shape[0]}")

        
    X_train, df_train = inclusion_exclusion_new(X_train, df_train, TASK)
    X_val, df_val = inclusion_exclusion_new(X_val, df_val, TASK)
    #X_test, df_test = inclusion_exclusion_new(X_test, df_test, TASK)

    print(f"Total number of ECGs in train set (after exclusions): {X_train.shape[0]}")
    print(f"Total number of ECGs in val set (after exclusions): {X_val.shape[0]}")
    #print(f"Total number of ECGs in test set (after exclusions): {X_val.shape[0]}")

    plot_12_lead_ecg(X_train[ECG_SAMPLE_PLOT,:,:], sampling_rate=FS, description="before_preprocessing")

    if RMV_BLW == True:
        print("Removing baseline wander..")
        X_train = remove_baseline_wander(X_train, fs = FS)
        X_val = remove_baseline_wander(X_val, fs = FS)
        plot_12_lead_ecg(X_train[ECG_SAMPLE_PLOT,:,:], sampling_rate=FS, description="baseline_removal")
    
    if NOTCH_FILTER == True:
        print("Applying notch filter..")
        X_train = notch_filter(X_train)
        X_val = notch_filter(X_val)
        plot_12_lead_ecg(X_train[ECG_SAMPLE_PLOT,:,:], sampling_rate=FS, description="notch_filter")

    if STD_SCALE == True:
        print("Applying standard scaler..")
        X_train, X_val = scale_signals(X_train, X_val, "./models/scaler/" + model_str)
        plot_12_lead_ecg(X_train[ECG_SAMPLE_PLOT,:,:], sampling_rate=FS, description="std_scale")

    #norm = normalize_ecg(X_train[:10,:,:])

    #plot_12_lead_ecg(norm[0,:,:], sampling_rate=FS, description="after_normalizing")

    y_train = df_train["label"]
    y_val = df_val["label"]
    #y_test = df_test["label"]

    y_train = preprocess_labels(y_train, TASK)
    y_val = preprocess_labels(y_val, TASK)
    #y_test = preprocess_labels(y_test, TASK)

    
    if TASK == "task5":
        y_train = tf.keras.utils.to_categorical(y_train)
        y_val = tf.keras.utils.to_categorical(y_val)
        #y_test = tf.keras.utils.to_categorical(y_test)
    
    print(X_train.shape)
    print(y_train.shape)
    
    print("Klasser trening :",np.unique(y_train, return_counts=True))
    print("Klasser validering :",np.unique(y_val, return_counts=True))
    #print("Klasser test :",np.unique(y_test, return_counts=True))

    my_callbacks = []
    csv_logger = tf.keras.callbacks.CSVLogger("./reports/logs/" + model_str + ".csv")
    my_callbacks.append(csv_logger)



    if len(y_train.shape) == 1:
        num_classes = 1
    else:
        num_classes = y_train.shape[1]


    #X_val = normalize_ecg(X_val)

    checkpoint_filepath = f'./temp_train/'
    os.makedirs(checkpoint_filepath, exist_ok=True)
    checkpoint_filepath += 'model.weights.h5'

    checkpoint_callback = tf.keras.callbacks.ModelCheckpoint(
        filepath=checkpoint_filepath,
        save_best_only=True,
        monitor=MONITOR_METRIC,
        mode=MONITOR_MODE,
        save_weights_only=True
    )
    my_callbacks.append(checkpoint_callback)



    model = build_inception_model(input_shape = (ecg_len,12), num_classes=num_classes, clf=TASK, use_residual=USE_RESIDUAL, 
    lr_init = LR_INIT, kernel_size=KERNEL_SIZE, bottleneck_size=BOTTLENECK_SIZE, nb_filters=NB_FILTERS)
    model.compile(optimizer = tf.keras.optimizers.AdamW(learning_rate = 0.00001), loss = tf.keras.losses.BinaryCrossentropy(), 
    metrics = [tf.keras.metrics.AUC(curve='ROC',name="AUROC"),tf.keras.metrics.AUC(curve='PR',name="AUPRC"),
            tf.keras.metrics.RecallAtPrecision(0.5, name="SensAtPrec"),tf.keras.metrics.SensitivityAtSpecificity(0.99, name="SensAtSpec")])
    
    balanced_gen = BalancedBatchGeneratorECG(X_train, np.asarray(y_train), BS, augment_fn=lambda batch: augment_ecg_batch(batch, fs=100, noise_std=0.01))
    history = model.fit(balanced_gen, epochs=EPOCHS, #steps_per_epoch=X_train.shape[0]/BS, 
    #history = model.fit(training_generator, epochs=EPOCHS, steps_per_epoch=X_train.shape[0]/BS, 
                        validation_data=(X_val,y_val), validation_steps=X_val.shape[0]/BS, 
                        callbacks=my_callbacks, shuffle=True,
                        verbose=1)


    
    model.load_weights(checkpoint_filepath)
    model.save_weights("./models/" + model_str + ".weights.h5")
    
    y_pred_probs = model.predict(X_val)
    if TASK == "task4":
        y_pred_probs = coral.ordinal_softmax(y_pred_probs)
        y_val = tf.keras.utils.to_categorical(y_val)

    if ((TASK == "task4") | (TASK == "task5")):
        metrics_data = []
        for class_index in range(4):
            precision, sensitivity, specificity = compute_metrics(y_val, y_pred_probs, class_index)
            print(f"Class {class_index}: Precision={precision:.2f}, Sensitivity={sensitivity:.2f}, Specificity={specificity:.2f}")
            metrics_data.append({
            "Class": class_index,
            "Precision": precision,
            "Sensitivity": sensitivity,
            "Specificity": specificity
            })
    
    else:
        metrics_data=[]
        y_pred = (y_pred_probs >= 0.5).astype(int)
        precision = precision_score(y_val.ravel(), y_pred.ravel())
        sensitivity = recall_score(y_val.ravel(), y_pred.ravel(), pos_label=1)
        specificity = recall_score(y_val.ravel(), y_pred.ravel(), pos_label=0)
        metrics_data.append({
            "Precision": precision,
            "Sensitivity": sensitivity,
            "Specificity": specificity
            })

    # Convert the list to a DataFrame
    metrics_df = pd.DataFrame(metrics_data)

    # Save the DataFrame to a CSV file
    metrics_df.to_csv(f"./reports/train_val_results/" + model_str + ".csv", index=False)
    shutil.rmtree("./temp_train/")


    

if __name__ == '__main__':
    run(get_parser().parse_args(sys.argv[1:]))
