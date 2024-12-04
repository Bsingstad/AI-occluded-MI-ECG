import os
import pandas as pd
import numpy as np
from tqdm import tqdm

path = "../../../data/ahus_ecg/dataset_JR/"

ecg_id = pd.read_csv("./ecg_match_gcp_051124.csv", dtype={"jobID":str})
#for filename in os.listdir(path):
#    print(filename)
#print(pd.read_csv(path+"20241015.031622.491818", header=None).shape)
#print(np.loadtxt(path+"20241015.031622.491818",delimiter=',').shape)
#print(ecg_id["jobID"])



ecg_match = []
ecg_shape = []
jobid_list = []
for filename in tqdm(os.listdir(path)):
    if filename.replace(".csv","") in ecg_id["jobID"].values:
        jobid_list.append(filename.replace(".csv",""))
        ecg_shape.append(np.loadtxt(path+filename,delimiter=',').shape[0])
        ecg_match.append(1)
    else:
        jobid_list.append(filename.replace(".csv",""))
        ecg_shape.append(np.nan)
        ecg_match.append(0)

df = pd.DataFrame({"jobID":np.asarray(jobid_list), "ecg_shape":np.asarray(ecg_shape), "match_in_gcp":np.asarray(ecg_match)})
print("number of matched ECGs:")
print(np.unique(df["match_in_gcp"], return_counts=True))
print("shape:")
print(np.unique(df["ecg_shape"], return_counts=True))

df.to_csv("./ecgs_matched_in_gcp051124.csv", index=False)


