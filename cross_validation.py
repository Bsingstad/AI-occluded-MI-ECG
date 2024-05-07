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

from src.models.model import *
from src.models.utils import *

print(get_formatted_date())



# Parse arguments.
def get_parser():
    description = 'Cross-validate model(s).'
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument('-d', '--data_folder', type=str, required=True)
    parser.add_argument('-c', '--config_file', type=str, required=True)
    parser.add_argument('-r', '--results_folder', type=str, required=True)
    return parser

# Run the code.
def run(args):
    # implement code here
    #train_digitization_model(args.data_folder, args.model_folder, args.verbose) ### Teams: Implement this function!!!
    #train_dx_model(args.data_folder, args.model_folder, args.verbose) ### Teams: Implement this function!!!
    pass

if __name__ == '__main__':
    run(get_parser().parse_args(sys.argv[1:]))