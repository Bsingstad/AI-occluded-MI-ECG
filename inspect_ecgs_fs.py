import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

df = pd.read_csv("ecg_data.csv")
sns.histplot(data=df, x="HR", hue="ECG_len", bins=20, kde=False, alpha=0.6)


plt.xlabel("HR")
plt.ylabel("Count")
plt.title("Histogram of HR grouped by ECG_len")
plt.savefig("hist.png")
plt.show()