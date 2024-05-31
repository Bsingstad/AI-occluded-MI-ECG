import json
import pandas as pd
import matplotlib.pyplot as plt
import os
import argparse
import sys

from src.visualization.visualize_tuning import extract_trial_data_safe

# Parse arguments.
def get_parser():
    description = 'Plot tuning data'
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument('-d', '--tuning_folder', type=str, required=True)
    parser.add_argument('-o', '--output_folder', type=str, required=True)
    return parser


# Run the code.
def run(args):

    # Directory containing the trial folders
    task_folder_path = args.tuning_folder
    os.makedirs(args.output_folder, exist_ok=True)
    print(task_folder_path)
    
    task = task_folder_path.split("/")[-2]
    print(task)
    # Extract data from all trial folders with error handling
    task_files = os.listdir(task_folder_path)
    trial_data_list_safe = []
    for trial_folder in [f for f in task_files if f.startswith('trial_')]:
        trial_path = os.path.join(task_folder_path, trial_folder)
        trial_data_list_safe.append(extract_trial_data_safe(trial_path))

    # Convert the list of dictionaries to a DataFrame
    trials_df_safe = pd.DataFrame(trial_data_list_safe)
    print(trials_df_safe)

    # Scatter plot of all hyperparameters vs. validation AUROC
    fig, axes = plt.subplots(2, 3, figsize=(18, 12))
    fig.suptitle('Hyperparameters vs. Validation AUROC')

    # All hyperparameters
    hyperparameters = ['depth', 'kernel_size', 'bottleneck_size', 'nb_filters', 'use_residual', 'learning_rate']
    for i, param in enumerate(hyperparameters):
        ax = axes[i//3, i%3]
        ax.scatter(trials_df_safe[param], trials_df_safe['val_AUROC'], color='C0')
        ax.set_xlabel(param)
        ax.set_ylabel('Validation AUROC')
        ax.set_title(f'{param} vs. Validation AUROC')
        if param == 'learning_rate':
            ax.set_xscale('log')
        elif param == 'use_residual':
            ax.set_xticks([0, 1])
            ax.set_xticklabels(['No', 'Yes'])

    plt.tight_layout(rect=[0, 0, 1, 0.96])
    plt.savefig(args.output_folder + task + "_hyperparam" + ".png")

    plt.gca()
    plt.figure()
    plt.plot(trials_df_safe["score"], marker="o")
    
    plt.xlabel("Trial number")
    plt.ylabel("Score (AUROC)")
    plt.savefig(args.output_folder + task + ".png")

if __name__ == '__main__':
    run(get_parser().parse_args(sys.argv[1:]))

