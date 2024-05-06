import os
import pandas as pd

def ecg_id_to_df(ecg_files_path):
    return pd.DataFrame({"jobID_JR":[i.strip(".npy") for i in os.listdir(ecg_files_path)]})