import argparse
import sys
import yaml
from sklearn.model_selection import train_test_split
import pandas as pd
import numpy as np
from tqdm import tqdm
import tensorflow as tf
from src.models.utils import *
from src.models.model import build_inception_model, build_convNeXt_model, build_xresnet101,build_inception_model_coronary
import matplotlib.pyplot as plt
import os
import coral_ordinal as coral
from scipy import signal
import shutil
from tensorflow.keras.models import Model
from src.models.model import *
from src.models.model_new import *
from src.models.utils import get_best_hyperparameters
from src.models.train_model import run_training
from src.data.ecg.preprocess import exclude_flat_ecgs,process_ecg_signals,read_label_file, ecg_id_to_df, merge_labels_and_ecg_id, inclusion_exclusion,inclusion_exclusion_new, read_config_file, load_data, preprocess_labels, parse_csv
from src.data.ecg.load_data import load_ecg, BalancedBatchGeneratorECG, BalancedBatchGeneratorBinary, batch_generator, generate_data, read_cv_file
from src.data.ecg.augmentation import scale_all_signals, standardize_ecg_signals, myscaler, preprocess_signals,scheduler, create_ecg_dataloader, random_shift_ecg_numpy, augment_ecg_batch, add_noise, remove_baseline_wander, scale_signals, notch_filter
from src.visualization.visualize import plot_12_lead_ecg
from src.data.labels.metrics import compute_metrics
import psutil
import json
from sklearn.metrics import precision_score, recall_score, confusion_matrix
from cleanlab.filter import find_label_issues
from cleanlab.outlier import OutOfDistribution
import cleanlab
import umap
import time
from tensorflow.keras import layers, Model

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
    EPOCHS = 10
    BS = 32
    RMV_BLW = False
    STD_SCALE = False
    NOTCH_FILTER = False
    DEPTH = 3
    USE_RESIDUAL = True
    LR_INIT = 0.001
    KERNEL_SIZE = 60
    PARALLEL_BLOCKS = 4
    BOTTLENECK_SIZE = 32
    NB_FILTERS = 32
    FS = 100
    train_name = "coronary_data"
    train_path = "./data/processed/" + train_name + "_" + str(FS) + "hz.npy"
    ecg_len = 1000

    df_dev = read_label_file(args.train_labels)
    df_test = read_label_file(args.test_labels)
    cv_split = read_cv_file(args.cv_files)


    #print(cv_split["Fold_1"]["Train"])
    df_train = df_dev.iloc[cv_split["Fold_1"]["Train"]]
    df_val = df_dev.iloc[cv_split["Fold_1"]["Val"]]


    load_ecg(args.data_folder, df_dev["jobID"], FS, name=train_name)
    #load_ecg(args.data_folder, df_test["jobID"], FS, name=test_name)
    jobid = df_dev["jobID"]
    print("lenght job id: ", jobid.shape[0])
    print("lenght unique job id: ", jobid.nunique())

    X_dev = np.load(train_path)
    #X_test = np.load(test_path)
            

    X_train = X_dev[cv_split["Fold_1"]["Train"]]
    X_val = X_dev[cv_split["Fold_1"]["Val"]]
    jobid_train = jobid[cv_split["Fold_1"]["Train"]]
    jobid_val = jobid[cv_split["Fold_1"]["Val"]]

    jobid_train = np.asarray(jobid_train)


    print(f"Total number of ECGs in train set: {X_train.shape[0]}")
    print(f"Total number of ECGs in val set: {X_val.shape[0]}")



    # Assuming df is your DataFrame with the culprit_cols
    # Define the groups
    groups = {
        'hovedstamme': ['SEGMENT_CULPRIT_5_OR'],
        'RCA': [f'SEGMENT_CULPRIT_{n}_OR' for n in [1, 2, 3, 4, 18]],
        'LCx': [f'SEGMENT_CULPRIT_{n}_OR' for n in [6, 7, 8, 9, 10, 20]],
        'LAD': [f'SEGMENT_CULPRIT_{n}_OR' for n in [11, 12, 13, 14, 15, 16, 17]],
        'unknown': ['SEGMENT_CULPRIT_19_OR']
    }

    # Create new columns for each group
    for group_name, cols in groups.items():
        # If any column in the group has a 1, the group gets a 1
        df_train[group_name] = df_train[cols].max(axis=1)
        df_val[group_name] = df_val[cols].max(axis=1)

    # The DataFrame now has new columns: 'hovedstamme', 'RCA', 'LCx', 'LAD', 'unknown'
        
    culprit_cols = ["hovedstamme","RCA","LCx","LAD","unknown"]
    #culprit_cols = [f'SEGMENT_CULPRIT_{n}_OR' for n in range(1, 21)]
    stenosis_cols = [f'SEGMENT_HIGH_{n}' for n in range(1, 21)]
    

    y_train_culprit = df_train[culprit_cols].astype(float)
    y_train_stenosis = df_train[stenosis_cols]
    y_train_stenosis = y_train_stenosis/6

    y_val_culprit = df_val[culprit_cols].astype(float)
    y_val_stenosis = df_val[stenosis_cols]
    y_val_stenosis = y_val_stenosis/6


    

    # Backbone: remove the classifier head by setting num_classes=None or 0
    model = build_inception_model_coronary(
        input_shape=(ecg_len, 12))



    history = model.fit(x=X_train, y=[y_train_stenosis,y_train_culprit], batch_size=BS, epochs=EPOCHS, steps_per_epoch=X_train.shape[0]/BS, 
    #history = model.fit(training_generator, epochs=EPOCHS, steps_per_epoch=X_train.shape[0]/BS, 
                        validation_data=(X_val,(y_val_stenosis,y_val_culprit)), validation_steps=X_val.shape[0]/BS, shuffle=True,
                        verbose=1)
    
    # Get predictions for all X_val
    predictions = model.predict(X_val)

    # Extract predictions for y_val_stenosis (assuming it's the first output of the model)
    y_pred_stenosis = predictions[0]  # Adjust index if stenosis is not the first output

    # Convert predictions and actual values to a DataFrame
    # Assuming y_val_stenosis is a DataFrame or array-like with appropriate shape
    df_results = pd.DataFrame({
        'y_val_stenosis_actual': np.array(y_val_stenosis).flatten(),  # Adjust if y_val_stenosis has multiple columns
        'y_val_stenosis_pred': y_pred_stenosis.flatten()  # Flatten to ensure 1D array
    })

    # Save the DataFrame to a CSV file
    df_results.to_csv('predictions_stenosis.csv', index=False)
    

    from sklearn.metrics import multilabel_confusion_matrix

    import tensorflow as tf
    from sklearn.metrics import multilabel_confusion_matrix
    import time

    output_file = "evaluation_results.txt"

    # ---------- Culprit predictions and confusion matrices ----------
    y_val_pred_culprit = model.predict(X_val)[1]  # index 1 = culprit tower
    y_val_pred_culprit_bin = (y_val_pred_culprit >= 0.5).astype(int)

    cm_culprit = multilabel_confusion_matrix(y_val_culprit, y_val_pred_culprit_bin)

    with open(output_file, "w") as f:
        f.write("Culprit confusion matrices for each segment:\n")
        for i, cm in enumerate(cm_culprit):
            f.write(f"Segment {i}:\n{cm}\n\n")

    # ---------- Stenosis predictions and MAE ----------
    y_val_pred_stenosis = model.predict(X_val)[0] * 6  # index 0 = stenosis tower
    y_val_stenosis_original = y_val_stenosis * 6

    # Compute per-segment MAE
    mae_per_segment = tf.reduce_mean(tf.abs(y_val_stenosis_original - y_val_pred_stenosis), axis=0)
    overall_mae = tf.reduce_mean(mae_per_segment).numpy()

    with open(output_file, "a") as f:  # append MAE results
        f.write("Stenosis MAE for each segment:\n")
        for i, mae in enumerate(mae_per_segment.numpy()):
            f.write(f"Segment {i}: {mae:.4f}\n")
        f.write(f"\nOverall MAE for stenosis: {overall_mae:.4f}\n")

    print(f"Evaluation results written to {output_file}")



if __name__ == '__main__':
    run(get_parser().parse_args(sys.argv[1:]))
