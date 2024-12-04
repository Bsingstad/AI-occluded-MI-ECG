import os
import pandas as pd
import numpy as np
from tqdm import tqdm

path = "../../../data/ahus_ecg/dataset_JR/"

ecg_id = pd.read_csv("./ecgs_matched_in_gcp_with_excl_051124.csv", dtype={"jobID":str})

cnt=0
for filename in tqdm(os.listdir(path)):
    if filename.replace(".csv","") in ecg_id["jobID"].values:
        ecg = np.loadtxt(path+filename,delimiter=',')
        ecg_reshape = np.reshape(ecg, (-1, 12), order="A")
        #if np.any(np.all(ecg_reshape == 0, axis=0)):
        if np.all(ecg_reshape == 0):
            cnt += 1

print("ECGs with one or more 0-value:", cnt)



