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
import tensorflow as tf

from src.models.model import *
from src.models.utils import get_best_hyperparameters
from src.models.train_model import run_training
from src.data.ecg.preprocess import read_label_file, ecg_id_to_df, merge_labels_and_ecg_id, inclusion_exclusion, read_config_file, load_data, preprocess_labels
from src.data.ecg.load_data import load_ecg


# Parse arguments.
def get_parser():
    description = 'Train model(s).'
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument('-d', '--data_folder', type=str, required=True)
    parser.add_argument('-l', '--label_file_path', type=str, required=True)
    parser.add_argument('-c', '--config_file', type=str, required=True)
    parser.add_argument('-r', '--results_folder', type=str, required=True)
    parser.add_argument('-m', '--model_folder', type=str, required=True)
    parser.add_argument('-p', '--hyperparam_folder', type=str, required=True)
    parser.add_argument('-n', '--model_name', type=str, default="model1")
    parser.add_argument('-t', '--task', type=str, default="task1")
    
    return parser

# Run the code.
def run(args):
    # implement code here:
    config_file = read_config_file(args.config_file)
    config_file = config_file[args.task]
    config_file = get_best_hyperparameters(args.hyperparam_folder, args.task, config_file)
    
    labels = read_label_file(args.label_file_path)
    df_ecg_id = ecg_id_to_df(args.data_folder)
    merged_data = merge_labels_and_ecg_id(labels, df_ecg_id)
    included_data = inclusion_exclusion(merged_data, args.task)
    print(included_data)
    X_data, y_data = load_data(args.data_folder, included_data, label_name="label")
    y_data = preprocess_labels(y_data, args.task)
    if config_file["hyperparams"]["Classification"] == "cat":
        y_data = tf.keras.utils.to_categorical(y_data)
    X_train, X_val, y_train, y_val = train_test_split(X_data, y_data, test_size=0.15, random_state=1)   
    model, history = run_training(X_train, y_train, X_val, y_val, args.task, config_file)
    
    model.save("./models/model_" + args.task + "_" + args.model_name + ".h5")
    model.save_weights("./models/model_weights_" + args.task + "_" + args.model_name + ".h5")

if __name__ == '__main__':
    run(get_parser().parse_args(sys.argv[1:]))
