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
import numpy as np
from sklearn.model_selection import train_test_split

from src.models.model import *
from src.models.utils import get_best_hyperparameters
from src.models.train_model import run_training
from src.data.ecg.preprocess import read_label_file, ecg_id_to_df, merge_labels_and_ecg_id, inclusion_exclusion, read_config_file,read_data_shape, load_data, preprocess_labels



# Parse arguments.
def get_parser():
    description = 'Train model(s).'
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument('-d', '--data_folder', type=str, required=True)
    parser.add_argument('-l', '--label_file_path', type=str, required=True)
    return parser

# Run the code.
def run(args):
    # implement code here:
    
    labels = read_label_file(args.label_file_path)
    print("Shape start: ", labels.shape)
    df_ecg_id = ecg_id_to_df(args.data_folder)
    merged_data = merge_labels_and_ecg_id(labels, df_ecg_id)
    print("Shape after merge with ecg names: ", labels.shape)
    merged_data["label"] = 0

    merged_data_new = read_data_shape(args.data_folder, merged_data, label_name="label")

    print("Shapes: ", np.unique(merged_data_new["shape"], return_counts=True))

    print("Zero vs nonzero: ", np.unique(merged_data_new["zero"], return_counts=True))

if __name__ == '__main__':
    run(get_parser().parse_args(sys.argv[1:]))
