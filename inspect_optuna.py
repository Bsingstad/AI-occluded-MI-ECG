import optuna
import pandas as pd

# =========================
# CONFIG — EDIT THESE
# =========================
STUDY_NAME = "ecg_ordinal_optuna"
STORAGE = "sqlite:///ecg_ordinal_optuna.db"   # or None if in-memory

# =========================
# LOAD STUDY
# =========================
if STORAGE:
    study = optuna.load_study(study_name=STUDY_NAME, storage=STORAGE)
else:
    raise ValueError("In-memory studies cannot be loaded; use a storage backend.")


# Convert to DataFrame
df = study.trials_dataframe()

# Keep only completed trials + minmax_scale == True
filtered = df[
    (df["state"] == "COMPLETE") &
    (df["params_minmax_scale"] == True)
]

# Check if any valid trials exist
if filtered.empty:
    print("No completed trials with minmax_scale=True")
else:
    # Best trial among filtered
    best_row = filtered.sort_values("value", ascending=False).iloc[0]

    print("Best value (minmax_scale=True):", best_row["value"])
    print("\nBest params:")
    
    # Extract parameter columns
    param_cols = [c for c in df.columns if c.startswith("params_")]
    for c in param_cols:
        print(f"{c.replace('params_', '')}: {best_row[c]}")