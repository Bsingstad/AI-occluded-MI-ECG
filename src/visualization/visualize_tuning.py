import json
import pandas as pd
import matplotlib.pyplot as plt
import os

# Function to extract data from a single trial file with error handling for missing 'val_AUROC'
def extract_trial_data_safe(trial_path):
    trial_json_path = os.path.join(trial_path, 'trial.json')
    with open(trial_json_path, 'r') as trial_file:
        trial_data = json.load(trial_file)
    
    hyperparameters = trial_data['hyperparameters']['values']
    score = trial_data['score']
    
    # Handle missing 'val_AUROC' key
    metrics = trial_data['metrics']['metrics'].get('val_AUROC', {'observations': [{'value': [None]}]})['observations'][0]['value'][0]
    
    # Convert use_residual to categorical (0 and 1)
    hyperparameters['use_residual'] = int(hyperparameters['use_residual'])
    
    trial_info = hyperparameters
    trial_info['score'] = score
    trial_info['val_AUROC'] = metrics
    
    return trial_info
