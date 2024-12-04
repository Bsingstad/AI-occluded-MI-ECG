import os
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


ecg_path = "../../../data/ahus_ecg/dataset_JR/"

df = pd.read_csv("./ecgs_matched_in_gcp051124.csv")
df = df.dropna()



ecg_lens = np.array([30000,60000, 66000 ,120000]) 

print(df.shape)

df_select = df[df["ecg_shape"].isin(ecg_lens)]

print(df_select.shape)

df_select['problem_ecg'] = df_select['ecg_shape'].apply(lambda x: 1 if x == 66000 else 0)

print(np.unique(df_select['problem_ecg'], return_counts=True))

print(df_select.head())

df_select.to_csv("./ecgs_matched_in_gcp_with_excl_051124.csv", index=False)

