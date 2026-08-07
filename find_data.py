import argparse
import sys
import yaml
import numpy as np
import os
import pandas as pd
import matplotlib.pyplot as plt
from scipy import signal
from src.data.ecg.load_data import load_ecg



# Parse arguments.
def get_parser():
    description = 'Look for data.'
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument('-l', '--train_labels', type=str, required=True)
    #parser.add_argument('-t', '--test_labels', type=str, required=True)
    parser.add_argument('-d', '--data_folder', type=str, required=True)
    return parser


# Run the code.
def run(args):
    fs = 250
    df = pd.read_csv(args.train_labels)
    load_ecg(args.data_folder, df["jobID"][:100], fs)
    """
    original_len = []
    new_len = []
    ecg_data = []
    df = pd.read_csv(args.train_labels)
    for filename in df["jobID"][:100]:
        ecg_file = np.loadtxt(os.path.join(args.data_folder, filename + ".csv"),delimiter=',')
        ecg_reshape = np.reshape(ecg_file, (-1, 12), order="A")
        original_len.append(ecg_reshape.shape[0])
        ecg_resample = signal.resample(ecg_reshape,1000,axis=0)
        new_len.append(ecg_resample.shape[0])
        ecg_data.append(ecg_resample)
    ecg_data = np.asarray(ecg_data)
    print(ecg_data.shape)

    with open('./data/processed/ecgs_100hz.npy', 'wb') as f:
        np.save(f, ecg_data)

    #print(os.listdir(args.data_folder))   
    """ 

if __name__ == '__main__':
    run(get_parser().parse_args(sys.argv[1:]))
