#!/usr/bin/env python

# This file contains functions for training models. You can run it as follows:
#
#   python train.py -d data -c config -r results -m models
#
# where 'data' is a folder containing the data, 'config' is a file containing the model configs, 'results' is a folder for storing the results and 'model' is a folder to store the models
# verbosity flag.

import argparse
import sys
import yaml
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score
import pandas as pd

from src.models.model import *
from src.models.utils import *
from src.models.train_model import run_training
from src.data.ecg.preprocess import read_label_file, ecg_id_to_df, merge_labels_and_ecg_id, inclusion_exclusion, read_config_file, load_data, preprocess_labels
from src.data.ecg.ptbxl import load_dataset, compute_label_aggregations



# Parse arguments.
def get_parser():
    description = 'Do prediction'
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument('-d', '--data_folder', type=str, required=True)
    parser.add_argument('-s', '--data_set', type=str, required=True)
    parser.add_argument('-l', '--label_file_path', type=str, required=True)
    parser.add_argument('-t', '--task', type=str, default="task1")
    return parser

# Run the code.
def run(args):
    RESULT_PATH = "./reports/test_results/"
    INPUT_SHAPE = (1000,12)
    if args.data_set == "ptbxl":
        X_data = np.load(args.data_folder + "X_data_ptbxl.npy")
        X_data = np.moveaxis(X_data,1,-1)
        y_data = np.load(args.data_folder + "y_data_ptbxl.npy")
        merged_data = pd.DataFrame({"labels": y_data[:,1]})
        #X_data, raw_labels = load_dataset(args.data_folder)
        #labels = compute_label_aggregations(raw_labels, args.data_folder, "superdiagnostic")
        #y_data = labels
    elif args.data_set == "ahus":
        labels = read_label_file(args.label_file_path)
        df_ecg_id = ecg_id_to_df(args.data_folder)
        merged_data = merge_labels_and_ecg_id(labels, df_ecg_id)
        X_data, y_data = load_data(args.data_folder, merged_data, label_name="label")

    else:
        print("wrong dataset name")

    #included_data = inclusion_exclusion(merged_data, args.task)
    #print(included_data)

    #y_data = preprocess_labels(y_data, args.task)
    model = tf.keras.models.load_model("./models/model_" + args.task + "_50_epoch.h5")
    y_hat = model.predict(X_data)

    if (args.task == "task4") | (args.task == "task5"):
        y_hat = y_hat.argmax(axis=1)

    merged_data["predictions"] = y_hat
    

    os.makedirs(RESULT_PATH, exist_ok=True)
    print(merged_data.head(10))
    if args.data_set == "ptbxl":
        merged_data.to_csv(RESULT_PATH + "results_" + args.task + "ptbxl.csv")
    elif args.data_set == "ahus":
        merged_data.to_csv(RESULT_PATH + "results_" + args.task + ".csv")

if __name__ == '__main__':
    run(get_parser().parse_args(sys.argv[1:]))
