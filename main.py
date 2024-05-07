import numpy as np
import os

file_path = "../../bjorn_jostein_singstad/data/npy_ecg_ahus_100hz/"

print(os.listdir(file_path)[0])
print(np.load(file_path + "/" + os.listdir(file_path)[0]))