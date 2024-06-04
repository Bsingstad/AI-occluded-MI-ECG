#!/usr/bin/env python

# This file contains functions for training models. You can run it as follows:
#
#   python train.py -d data -c config -r results
#
# where 'data' is a folder containing the data, 'config' is a file containing the model configs, 'results' is a folder for storing the results and 'model' is a folder to store the models
# verbosity flag.

import argparse
import sys
import yaml
import numpy as np
import keras_tuner as kt
import tensorflow as tf

from src.models.model import *
from src.models.utils import *
from src.models.tuning import model_builder, cross_val_score, build_model
from src.data.ecg.preprocess import read_label_file, ecg_id_to_df, merge_labels_and_ecg_id, inclusion_exclusion, read_config_file, load_data, preprocess_labels


print(get_formatted_date())



# Parse arguments.
def get_parser():
    description = 'Train model(s).'
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument('-d', '--data_folder', type=str, required=True)
    parser.add_argument('-l', '--label_file_path', type=str, required=True)
    parser.add_argument('-c', '--config_file', type=str, required=True)
    parser.add_argument('-r', '--results_folder', type=str, required=True)
    parser.add_argument('-m', '--model_folder', type=str, required=True)
    parser.add_argument('-t', '--task', type=str, default="task1")
    return parser

# https://python.plainenglish.io/how-to-do-cross-validation-in-keras-tuner-db4b2dbe079a
class CVTuner(kt.engine.tuner.Tuner):
    def __init__(self, oracle, hypermodel, **kwargs):
        super(CVTuner, self).__init__(oracle, hypermodel, **kwargs)
        
    def run_trial(self, trial, x, y):
        cv_score = cross_val_score(self.hypermodel.build, x, y, trial.hyperparameters, self.project_name)
        self.oracle.update_trial(trial.trial_id, {'val_AUROC': cv_score})


# Run the code.
def run(args):
    # implement code here
    #train_digitization_model(args.data_folder, args.model_folder, args.verbose) ### Teams: Implement this function!!!
    #train_dx_model(args.data_folder, args.model_folder, args.verbose) ### Teams: Implement this function!!!

    config_file = read_config_file(args.config_file)
    #TODO: change this temporary workaround
    config_file = config_file[args.task]
    labels = read_label_file(args.label_file_path)
    df_ecg_id = ecg_id_to_df(args.data_folder)
    merged_data = merge_labels_and_ecg_id(labels, df_ecg_id)
    included_data = inclusion_exclusion(merged_data, args.task)
    print(included_data)
    X_data, y_data = load_data(args.data_folder, included_data, label_name="label")
    y_data = preprocess_labels(y_data, args.task)
    if config_file["hyperparams"]["Classification"] == "cat":
        y_data = tf.keras.utils.to_categorical(y_data)
    """
    if config_file["hyperparams"]["Classification"] == "ordinal":
        MONITOR_METRIC = "val_loss"
        MONITOR_MODE = "min"
    else: 
        MONITOR_METRIC = "val_AUROC"
        MONITOR_MODE = "max"
    """
    MONITOR_METRIC = "val_AUROC"
    MONITOR_MODE = "max"

    oracle = kt.oracles.BayesianOptimizationOracle(
        objective=kt.Objective(MONITOR_METRIC, direction=MONITOR_MODE), max_trials=25, num_initial_points=10
    )

    tuner = CVTuner(
        hypermodel = model_builder,
        oracle = oracle,
        directory='../bayesian_tuning/',
        project_name=args.task
    )


    tuner.search(X_data, y_data)
    #tuner.search(lambda hp: cross_val_score(lambda: build_model(hp), X_data, y_data, cv=5),
    #             #epochs=20,  # Used only for reporting purposes
    #             verbose=1)

if __name__ == '__main__':
    run(get_parser().parse_args(sys.argv[1:]))


