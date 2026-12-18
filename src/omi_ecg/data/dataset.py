"""PyTorch dataset for ECG arrays."""

import numpy as np
import torch
from torch.utils.data import ConcatDataset, DataLoader, Dataset


class ECGDataset(Dataset):
    """Returns (ECG of shape (leads, samples), target). `rows` selects a part of the array without copying it.

    target: class index, or a number for a regression head. troponin: optional array (ECGs, 3); the input is
    then the pair (ECG, troponin values).
    """

    def __init__(self, ecgs, classes, zscore, rows=None, troponin=None):
        self.ecgs = ecgs
        self.classes = np.asarray(classes)
        self.zscore = zscore
        self.rows = np.arange(len(self.classes)) if rows is None else np.asarray(rows)
        self.troponin = troponin

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        ecg = np.nan_to_num(np.array(self.ecgs[row], dtype=np.float32), nan=0.0).T
        if self.zscore:  # one mean and SD for the whole ECG, so amplitude differences between leads remain
            ecg = (ecg - ecg.mean()) / (ecg.std() + 1e-8)
        ecg = torch.from_numpy(np.ascontiguousarray(ecg))
        target = self.classes[row]
        if self.troponin is not None:
            return (ecg, torch.from_numpy(self.troponin[row])), target
        return ecg, target


def make_loader(*datasets, batch_size, shuffle=False, seed=0, num_workers=0):
    """Loader over one or more datasets. With `shuffle`, ECGs from all datasets are mixed in every batch."""
    dataset = datasets[0] if len(datasets) == 1 else ConcatDataset(datasets)
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle,
                      generator=torch.Generator().manual_seed(seed), num_workers=num_workers)
