import os
import matplotlib.pyplot as plt
import numpy as np

mydir = "../plot_ecgs/"
os.makedirs(mydir, exist_ok=True)

data_path1 = "../../bjorn_jostein_singstad/data/npy_ecg_ahus_100hz/"

npy_file = os.listdir(data_path1)[0]
print(npy_file)
#ecg = np.load(data_path1 + npy_file)

ecg = np.load(data_path1 + "20230515-124249.590188.npy")
 
plt.figure(figsize=(12,6))
for i in range(12):
    plt.subplot(4, 3, i+1)
    plt.plot(ecg[:,i])
plt.savefig(mydir + f"example.png")
plt.show()  