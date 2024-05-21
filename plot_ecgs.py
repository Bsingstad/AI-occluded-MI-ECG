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
import os

from src.models.model import *
from src.models.utils import *
from src.models.tuning import model_builder, cross_val_score, build_model
from src.data.ecg.preprocess import read_label_file, ecg_id_to_df, merge_labels_and_ecg_id, inclusion_exclusion, read_config_file, load_data, preprocess_labels
import matplotlib.pyplot as plt

print(get_formatted_date())



# Parse arguments.
def get_parser():
    description = 'Train model(s).'
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument('-d', '--data_folder', type=str, required=True)
    parser.add_argument('-l', '--label_file_path', type=str, required=True)
    return parser

# https://python.plainenglish.io/how-to-do-cross-validation-in-keras-tuner-db4b2dbe079a
class CVTuner(kt.engine.tuner.Tuner):
    def __init__(self, oracle, hypermodel, **kwargs):
        super(CVTuner, self).__init__(oracle, hypermodel, **kwargs)
        
    def run_trial(self, trial, x, y):
        cv_score = cross_val_score(self.hypermodel.build, x, y, trial.hyperparameters)
        self.oracle.update_trial(trial.trial_id, {'val_AUROC': cv_score})


# Run the code.
def run(args):
    # implement code here
    #train_digitization_model(args.data_folder, args.model_folder, args.verbose) ### Teams: Implement this function!!!
    #train_dx_model(args.data_folder, args.model_folder, args.verbose) ### Teams: Implement this function!!!
    mydir = "../plot_ecgs/"
    os.makedirs(mydir, exist_ok=True)
    labels = read_label_file(args.label_file_path)
    df_ecg_id = ecg_id_to_df(args.data_folder)
    merged_data = merge_labels_and_ecg_id(labels, df_ecg_id)
    included_data = inclusion_exclusion(merged_data, 1)
    included_data = included_data[included_data["label"] == 3]

    print(included_data.head())
    X_data, y_data = load_data(args.data_folder, included_data, label_name="label")
    y_data = preprocess_labels(y_data)
    for i in range(10):
        plt.figure(figsize=(12,6))
        for j in range(12):
            plt.subplot(4, 3, j+1)
            plt.plot(X_data[i,:,j])
        plt.savefig(mydir + f"mi_ecg_{i}.png")
        plt.show()  



if __name__ == '__main__':
    run(get_parser().parse_args(sys.argv[1:]))


