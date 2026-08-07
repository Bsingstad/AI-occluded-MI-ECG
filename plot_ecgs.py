import os
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


ecg_path = "../../../data/ahus_ecg/dataset_JR/"


"""
Not detected by model or experts
20230515-154726.720555
20230515-175640.652436
20230513-224905.300730
20230516-044408.716487
"""


ecg = np.loadtxt(ecg_path + "20230514-074721.762884" + ".csv",delimiter=',')


ecg_reshape = np.reshape(ecg, (-1, 12), order="A")
print(ecg_reshape.shape)



plt.figure(figsize=(12,6))
for i in range(12):
    plt.subplot(4, 3, i+1)
    plt.plot(ecg_reshape[:,i])
#plt.savefig("./plot_ecgs/" + f"example1.png")
plt.savefig("./plot_ecgs/" + f"example_" + str(ecg_reshape.shape[0]) + "STEMI4.png")
plt.show()  
