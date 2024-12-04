import os
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


ecg_path = "../../../data/ahus_ecg/dataset_JR/"

df = pd.read_csv("./ecgs_matched_in_gcp051124.csv")
df = df.dropna()



ecg_len = 120000

ecg_len = int(i)
print(ecg_len)

df_select = df[df["ecg_shape"]==ecg_len]
print(df_select.shape)


ecg_id = df_select["jobID"].values[0]


ecg = np.loadtxt(ecg_path + ecg_id + ".csv",delimiter=',')

#plt.figure(figsize=(12,3))
#plt.plot(ecg[:1000])
#plt.savefig("./plot_ecgs/" + f"example1_1.png")

ecg_reshape = np.reshape(ecg, (-1, 12), order="A")
print(ecg_reshape.shape)


plt.figure(figsize=(12,6))
for i in range(12):
    plt.subplot(4, 3, i+1)
    plt.plot(ecg_reshape[:,i])
#plt.savefig("./plot_ecgs/" + f"example1.png")
plt.savefig("./plot_ecgs/" + f"example_" + str(ecg_len) + "_ecg_length.png")
plt.show()  
