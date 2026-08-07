"""
import os
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

t = 10
ecg_path = "../../../data/ahus_ecg/dataset_JR/"

ecg_name = "20230512-231250.349424"

ecg_file = np.loadtxt(os.path.join(ecg_path, ecg_name + ".csv"),delimiter=',', dtype='int32')
ecg_file = np.reshape(ecg_file, (-1, 12), order="A")

ecg_file = ecg_file /1000

fs = ecg_file.shape[0] // t
print("Sample frequency: ", fs)


print(ecg_file.shape)
fig, axes = plt.subplots(3, 4, figsize=(15, 10))
axes = axes.flatten()  # Flatten to make it easier to iterate
# Iterate over the 12 plots
fig.suptitle(ecg_name)
for i in range(12):
    ax = axes[i]  # Current subplot
    # Draw large boxes (5mm by 5mm)
    ax.set_xticks(np.arange(0, t/fs + 0.2, 0.2), minor=False)
    ax.set_yticks(np.arange(-2, 2.5, 0.5), minor=False)
    ax.grid(which='major', color='red', linestyle='-', linewidth=0.5)

    # Draw small boxes (1mm by 1mm)
    ax.set_xticks(np.arange(0, t/fs + 0.04, 0.04), minor=True)
    ax.set_yticks(np.arange(-2, 2.5, 0.1), minor=True)
    ax.grid(which='minor', color='red', linestyle='-', linewidth=0.2)

    ax.plot(ecg_file[:,i], "k", lw=1.0)  # Plot each line with some transparency
    ax.set_title(f"Plot {i+1}")
    ax.set_xlabel("X-axis")
    ax.set_ylabel("Y-axis")

    #ax.set_xticks(np.arange(11))


# Adjust layout to prevent overlap
plt.savefig(f"./reports/figures/random_samples/id_" + ecg_name + ".png")

"""
import os
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

BOTTOM = - 0.500
TOP = 0.500

ecg_leads = [
    # Standard Limb Leads
    "Lead I", "Lead II", "Lead III",
    # Augmented Limb Leads
    "aVR", "aVL", "aVF",
    # Precordial Leads
    "V1", "V2", "V3", "V4", "V5", "V6",
]
# Parameters
t = 10  # Duration in seconds
ecg_path = "../../../data/ahus_ecg/dataset_JR/"
ecg_name = "20230512-154942.989750"

# Load and preprocess ECG data
ecg_file = np.loadtxt(os.path.join(ecg_path, ecg_name + ".csv"), delimiter=',', dtype='int32')
ecg_file = np.reshape(ecg_file, (-1, 12), order="A")
print("ECG max value: ", ecg_file.max())
ecg_file = ecg_file / 1000  # Scale data

fs = ecg_file.shape[0] // t  # Sampling frequency
print("Sample frequency:", fs)

# Time vector for the x-axis
time = np.linspace(0, t, ecg_file.shape[0])

# Set up the plot
fig, axes = plt.subplots(3, 4, figsize=(24, 12), constrained_layout=True)
axes = axes.flatten()
fig.suptitle(f"ECG Plot: {ecg_name}", fontsize=16)

# Plot each ECG lead
for i in range(12):
    ax = axes[i]
    ax.plot(time, ecg_file[:, i], color='black', lw=1.0)  # ECG signal
    
    # Customize grid (mimicking ECG paper)
    ax.set_xticks(np.arange(0, t + 0.2, 0.2), minor=False)  # Large boxes (5mm by 5mm)
    ax.set_yticks(np.arange(BOTTOM, TOP, 0.5), minor=False)
    ax.set_xticks(np.arange(0, t + 0.04, 0.04), minor=True)  # Small boxes (1mm by 1mm)
    ax.set_yticks(np.arange(BOTTOM, TOP, 0.1), minor=True)
    
    ax.grid(which='major', color='red', linestyle='-', linewidth=0.5)  # Major grid lines
    ax.grid(which='minor', color='red', linestyle='-', linewidth=0.2)  # Minor grid lines
    
    # Override tick labels to display only at 1-second intervals
    major_ticks = np.arange(0, t + 1, 1)  # Define 1-second intervals
    ax.set_xticks(major_ticks, minor=False)  # Set major ticks at 1-second intervals
    ax.set_xticklabels([f"{tick}" for tick in major_ticks])  # Set labels for major ticks


    # Titles and labels
    ax.set_title(ecg_leads[i], fontsize=12)
    ax.set_xlabel("Time (s)", fontsize=10)
    ax.set_ylabel("Amplitude (mV)", fontsize=10)
    ax.set_xlim([0, t])
    ax.set_ylim([BOTTOM -0.01, TOP + 0.1])

# Remove empty subplots if any
for j in range(12, len(axes)):
    fig.delaxes(axes[j])

# Save and show the figure
output_path = "./reports/figures/random_samples/"
os.makedirs(output_path, exist_ok=True)  # Ensure the directory exists
plt.savefig(os.path.join(output_path, f"id_{ecg_name}.png"), dpi=300)
plt.show()

