"""Cross-validation folds."""

import json

import numpy as np


def read_folds(path, labels, group_column=None):
    """Read {"Fold_1": {"Train": [rows], "Val": [rows]}, ...} as {name: (train_rows, val_rows)}.

    Raises an error if the same ECG, or the same patient when `group_column` is given, is found in both
    the training and the validation part of a fold.
    """
    with open(path, encoding="utf-8-sig") as file:
        content = json.load(file)
    folds = {name: (np.asarray(content[name]["Train"]), np.asarray(content[name]["Val"]))
             for name in sorted(content) if name.startswith("Fold_")}
    if not folds:
        raise ValueError(f"No keys named Fold_* in {path}")

    for name, (train, val) in folds.items():
        if max(train.max(), val.max()) >= len(labels):
            raise ValueError(f"{name} refers to rows that are not in the label file ({len(labels)} rows)")
        for column in filter(None, ["jobID", group_column]):
            values = labels[column].to_numpy()
            shared = np.intersect1d(values[train], values[val])
            if len(shared):
                raise ValueError(f"{name}: {len(shared)} values of '{column}' are in both train and validation")
    return folds
