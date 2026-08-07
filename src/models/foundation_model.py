import numpy as np
import pandas as pd
from collections import Counter
from tqdm import tqdm
from sklearn.metrics import classification_report, confusion_matrix
import os
from shutil import copyfile
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from torch.utils.data import DataLoader
import json
from sklearn.model_selection import train_test_split
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

import math
import os
import shutil
import h5py
import numpy as np
from time import gmtime, strftime
from matplotlib import pyplot as plt
from collections import Counter, OrderedDict


from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, roc_auc_score, average_precision_score, f1_score, confusion_matrix, balanced_accuracy_score, roc_curve
from sklearn.utils import resample
from sklearn.metrics import average_precision_score

import torch
import torch.nn as nn
import torch.nn.functional as F
#from coral_pytorch.layers import CoralLayer  # <- CORAL layer


from torch.utils.data import Dataset
from tqdm import tqdm
import warnings
warnings.filterwarnings("ignore", message="y_pred contains classes not in y_true")
warnings.filterwarnings("ignore", message="A single label was found in 'y_true' and 'y_pred'")

from sklearn.exceptions import UndefinedMetricWarning

warnings.filterwarnings("ignore", category=UndefinedMetricWarning)


import torch
import torch.nn as nn


class CoralLayer(nn.Module):
    """
    CORAL layer for ordinal regression.
    Implements the method from:
    Cao, Mirjalili, and Raschka (2020)
    'Rank Consistent Ordinal Regression for Neural Networks with Application to Age Estimation'
    Pattern Recognition Letters, https://doi.org/10.1016/j.patrec.2020.11.008
    """

    def __init__(self, size_in, num_classes, preinit_bias=True):
        super().__init__()
        self.size_in = size_in
        self.num_classes = num_classes

        # Core linear transformation (no bias)
        self.coral_weights = nn.Linear(size_in, 1, bias=False)

        # Initialize bias parameters
        if preinit_bias:
            self.coral_bias = nn.Parameter(
                torch.arange(num_classes - 1, 0, -1).float() / (num_classes - 1)
            )
        else:
            self.coral_bias = nn.Parameter(torch.zeros(num_classes - 1).float())

        # 👇 For backward compatibility with existing code like `self.dense.weight`
        # This allows `.weight` and `.bias` lookups to work seamlessly
        self.weight = self.coral_weights.weight
        self.bias = self.coral_bias

    def forward(self, x):
        """
        Forward pass through CORAL layer.

        Parameters
        -----------
        x : torch.Tensor, shape = (batch_size, num_features)

        Returns
        -----------
        logits : torch.Tensor, shape = (batch_size, num_classes - 1)
        """
        # linear output + learned bias thresholds
        logits = self.coral_weights(x) + self.coral_bias
        return logits
    

def my_eval_with_ci_thresh(
    gt, 
    pred, 
    n_bootstrap=1000, 
    ci_percentile=95
):
   
    n_task = gt.shape[1]
    
    rocaucs = []
    auprcs  = []
    ppvs    = []
    npvs    = []
    sensitivities = []
    specificities = []
    
    rocauc_cis = []
    auprc_cis  = []
    ppv_cis    = []
    npv_cis    = []
    sens_cis   = []
    spec_cis   = []

    for i in tqdm(range(n_task), desc="Evaluating tasks"):
        tmp_gt = np.nan_to_num(gt[:, i], nan=0)
        tmp_pred = np.nan_to_num(pred[:, i], nan=0)

        try:
            auroc_val = roc_auc_score(tmp_gt, tmp_pred)
        except ValueError:
            auroc_val = 0.0
        rocaucs.append(auroc_val)

        try:
            auprc_val = average_precision_score(tmp_gt, tmp_pred)
        except ValueError:
            auprc_val = 0.0
        auprcs.append(auprc_val)

        pred_labels = (tmp_pred > 0.5).astype(int)
        cm = confusion_matrix(tmp_gt, pred_labels).ravel()

        if len(cm) == 1:
            if pred_labels.sum() == 0:  # Only negative class predicted
                tn, fp, fn, tp = cm[0], 0, 0, 0
            else:  # Only positive class predicted
                tn, fp, fn, tp = 0, 0, 0, cm[0]
        else:
            tn, fp, fn, tp = cm

        # ============== 3) sensitivity (recall)
        sensitivity = tp / (tp + fn) if (tp + fn) > 0 else 0
        sensitivities.append(sensitivity)

        # ============== 4) specificity
        specificity = tn / (tn + fp) if (tn + fp) > 0 else 0
        specificities.append(specificity)

        # ============== 5) PPV (precision)
        ppv = tp / (tp + fp) if (tp + fp) > 0 else 0
        ppvs.append(ppv)

        # ============== 6) NPV
        npv = tn / (tn + fn) if (tn + fn) > 0 else 0
        npvs.append(npv)

        rocauc_ci = bootstrap_ci(
            gt[:, i], pred[:, i], metric='roc_auc',
            n_bootstrap=n_bootstrap,
            ci_percentile=ci_percentile
        )
        auprc_ci = bootstrap_ci(
            gt[:, i], pred[:, i], metric='auprc',
            n_bootstrap=n_bootstrap,
            ci_percentile=ci_percentile
        )
        ppv_ci = bootstrap_ci(
            gt[:, i], pred[:, i], metric='ppv',
            n_bootstrap=n_bootstrap,
            ci_percentile=ci_percentile
        )
        npv_ci = bootstrap_ci(
            gt[:, i], pred[:, i], metric='npv',
            n_bootstrap=n_bootstrap,
            ci_percentile=ci_percentile
        )
        sens_ci = bootstrap_ci(
            gt[:, i], pred[:, i], metric='sensitivity',
            n_bootstrap=n_bootstrap,
            ci_percentile=ci_percentile
        )
        spec_ci = bootstrap_ci(
            gt[:, i], pred[:, i], metric='specificity',
            n_bootstrap=n_bootstrap,
            ci_percentile=ci_percentile
        )

        rocauc_cis.append(rocauc_ci)
        auprc_cis.append(auprc_ci)
        ppv_cis.append(ppv_ci)
        npv_cis.append(npv_ci)
        sens_cis.append(sens_ci)
        spec_cis.append(spec_ci)

    rocaucs = np.array(rocaucs)
    auprcs  = np.array(auprcs)
    ppvs    = np.array(ppvs)
    npvs    = np.array(npvs)
    sensitivities = np.array(sensitivities)
    specificities = np.array(specificities)

    mean_rocauc = np.mean(rocaucs)
    mean_auprc  = np.mean(auprcs)
    mean_ppv    = np.mean(ppvs)
    mean_npv    = np.mean(npvs)
    mean_sens   = np.mean(sensitivities)
    mean_spec   = np.mean(specificities)

    mean_metrics_dict = {
        "AUROC": mean_rocauc,
        "AUPRC": mean_auprc,
        "PPV": mean_ppv,
        "NPV": mean_npv,
        "Sensitivity": mean_sens,
        "Specificity": mean_spec
    }
    metrics_per_task_dict = {
        "AUROC": rocaucs,
        "AUPRC": auprcs,
        "PPV": ppvs,
        "NPV": npvs,
        "Sensitivity": sensitivities,
        "Specificity": specificities
    }
    ci_per_task_dict = {
        "AUROC": rocauc_cis,
        "AUPRC": auprc_cis,
        "PPV": ppv_cis,
        "NPV": npv_cis,
        "Sensitivity": sens_cis,
        "Specificity": spec_cis
    }

    return mean_metrics_dict, metrics_per_task_dict, ci_per_task_dict



def bootstrap_ci(
    gt, 
    pred, 
    metric, 
    n_bootstrap=1000, 
    ci_percentile=95
):
    """
    Calculates confidence intervals for a given metric using bootstrapping.

    Args:
        gt: Ground truth labels (numpy array), shape: [N,]
        pred: Prediction probabilities (numpy array), shape: [N,]
        metric: One of ['roc_auc', 'auprc', 'ppv', 'npv', 'sensitivity', 'specificity']
        n_bootstrap: Number of bootstrap samples to generate
        ci_percentile: Percentile for the confidence intervals

    Returns:
        (lower_bound, upper_bound): tuple of floats
    """
    from sklearn.metrics import (roc_auc_score, average_precision_score, 
                                 confusion_matrix, f1_score)

    n = len(gt)
    metrics_list = []

    for _ in range(n_bootstrap):
        indices = np.random.choice(range(n), size=n, replace=True)
        gt_resampled = gt[indices]
        pred_resampled = pred[indices]

        if metric == 'roc_auc':
            try:
                val = roc_auc_score(gt_resampled, pred_resampled)
            except ValueError:
                val = 0.0

        elif metric == 'auprc':
            try:
                val = average_precision_score(gt_resampled, pred_resampled)
            except ValueError:
                val = 0.0

        else:
            pred_labels = (pred_resampled > 0.5).astype(int)
            cm = confusion_matrix(gt_resampled, pred_labels).ravel()
            if len(cm) == 1:
                if pred_labels.sum() == 0:  
                    tn, fp, fn, tp = cm[0], 0, 0, 0
                else:
                    tn, fp, fn, tp = 0, 0, 0, cm[0]
            else:
                tn, fp, fn, tp = cm

            if metric == 'sensitivity':   # recall
                val = tp / (tp + fn) if (tp + fn) > 0 else 0
            elif metric == 'specificity':
                val = tn / (tn + fp) if (tn + fp) > 0 else 0
            elif metric == 'ppv':  # precision
                val = tp / (tp + fp) if (tp + fp) > 0 else 0
            elif metric == 'npv':
                val = tn / (tn + fn) if (tn + fn) > 0 else 0
            else:
                val = 0.0

        metrics_list.append(val)

    alpha = (100 - ci_percentile) / 2
    lower_bound = np.percentile(metrics_list, alpha)
    upper_bound = np.percentile(metrics_list, 100 - alpha)
    return (lower_bound, upper_bound)



def quantile_accuracy(y_true, y_pred, quantiles):
    """
    :param y_true: 
    :param y_pred: 
    :param quantiles: e.g. [0.25, 0.5, 0.75]
    """
    quantile_errors = {}
    for q in quantiles:
        pred_quantile = np.percentile(y_pred, q * 100)
        true_quantile = np.percentile(y_true, q * 100)
        # calculate error
        quantile_errors[q] = abs(pred_quantile - true_quantile)
    
    return quantile_errors

def find_optimal_thresholds(gt, pred):
    optimal_thresholds = []
    for i in range(gt.shape[1]):
        fpr, tpr, thresholds = roc_curve(gt[:, i], pred[:, i])
        optimal_idx = np.argmax(tpr - fpr)  
        optimal_thresholds.append(thresholds[optimal_idx])
    return np.array(optimal_thresholds)


def my_eval_with_dynamic_thresh_and_roc(gt, pred, save_path=None):
    """
    Evaluates the model with dynamically adjusted thresholds for each task,
    and generates ROC curves with AUC values.

    Args:
        gt: Ground truth labels (numpy array)
        pred: Prediction probabilities (numpy array)

    Returns:
        - Overall mean of the metrics across all tasks
        - Per-metric mean across all tasks (as a list)
        - All metrics per task in a columnar format
        - ROC curves with AUC values and marked optimal operating points
    """
    optimal_thresholds = find_optimal_thresholds(gt, pred)
    n_task = gt.shape[1]
    rocaucs = []
    sensitivities = []
    specificities = []
    f1 = []
    
    plt.figure(figsize=(10, 8))
    
    for i in range(n_task):
        tmp_gt = np.nan_to_num(gt[:, i], nan=0)
        tmp_pred = np.nan_to_num(pred[:, i], nan=0)

        # ROC-AUC
        try:
            roc_auc = roc_auc_score(tmp_gt, tmp_pred)
            rocaucs.append(roc_auc)
        except:
            rocaucs.append(0.0)

        # Generate ROC curve
        fpr, tpr, thresholds = roc_curve(tmp_gt, tmp_pred)
        
        # Find the optimal threshold by minimizing distance to the top-left corner
        optimal_idx = np.argmax(tpr - fpr)
        optimal_threshold = thresholds[optimal_idx]
        optimal_fpr = fpr[optimal_idx]
        optimal_tpr = tpr[optimal_idx]

        # Plot ROC curve
        # plt.plot(fpr, tpr, label=f'Task {i+1} (AUC = {roc_auc:.2f})')
        # plt.scatter(optimal_fpr, optimal_tpr, marker='o', color='red', label=f'Optimal Point {i+1}', s=100)
        plt.plot(fpr, tpr, label=f'Task (AUC = {roc_auc:.3f})')
        plt.scatter(optimal_fpr, optimal_tpr, marker='o', color='red', label=f'Optimal Point', s=100)
        # plt.text(optimal_fpr, optimal_tpr, f'  (FPR={optimal_fpr:.2f}, TPR={optimal_tpr:.2f})', fontsize=10)

        # Sensitivity and Specificity
        pred_labels = (tmp_pred > optimal_thresholds[i]).astype(int)
        cm = confusion_matrix(tmp_gt, pred_labels).ravel()
        
        # Handle different sizes of confusion matrix
        if len(cm) == 1:
            # Only one class present in predictions
            if pred_labels.sum() == 0:  # Only negative class predicted
                tn, fp, fn, tp = cm[0], 0, 0, 0
            else:                       # Only positive class predicted
                tn, fp, fn, tp = 0, 0, 0, cm[0]
        else:
            tn, fp, fn, tp = cm

        # Calculate Sensitivity (True Positive Rate)
        sensitivity = tp / (tp + fn) if (tp + fn) > 0 else 0
        sensitivities.append(sensitivity)
        
        # Calculate Specificity (True Negative Rate)
        specificity = tn / (tn + fp) if (tn + fp) > 0 else 0
        specificities.append(specificity)

        f1s = f1_score(tmp_gt, pred_labels)
        f1.append(f1s)
    
    # Finalize ROC plot
    plt.plot([0, 1], [0, 1], linestyle='--', color='gray')
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    # plt.title('ROC Curves with AUC values and Optimal Operating Points')
    plt.legend(loc='lower right')
    plt.grid(False)
    
    # Save the figure if save_path is provided
    if save_path:
        plt.savefig(save_path)
    else:
        plt.show()
        
    # Convert lists to numpy arrays
    rocaucs = np.array(rocaucs)
    sensitivities = np.array(sensitivities)
    specificities = np.array(specificities)
    f1 = np.array(f1)
    
    # Calculate means for each metric
    mean_rocauc = np.mean(rocaucs)

    return mean_rocauc, rocaucs, sensitivities, specificities, f1


def my_eval_with_dynamic_thresh(gt, pred):
    """
    Evaluates the model with dynamically adjusted thresholds for each task.

    Args:
        gt: Ground truth labels (numpy array)
        pred: Prediction probabilities (numpy array)

    Returns:
        - Overall mean of the metrics across all tasks
        - Per-metric mean across all tasks (as a list)
        - All metrics per task in a columnar format
    """
    optimal_thresholds = find_optimal_thresholds(gt, pred)
    n_task = gt.shape[1]
    rocaucs = []
    sensitivities = []
    specificities = []
    f1 = []
    auprcs = []  # Step 2: Initialize list for AUPRC

    for i in range(n_task):
        tmp_gt = np.nan_to_num(gt[:, i], nan=0)
        tmp_pred = np.nan_to_num(pred[:, i], nan=0)

        # ROC-AUC
        try:
            rocaucs.append(roc_auc_score(tmp_gt, tmp_pred))
        except:
            rocaucs.append(0.0)

        # AUPRC  # Step 3: Calculate AUPRC
        try:
            auprc = average_precision_score(tmp_gt, tmp_pred)
            auprcs.append(auprc)
        except:
            auprcs.append(0.0)

        # Sensitivity and Specificity
        pred_labels = (tmp_pred > optimal_thresholds[i]).astype(int)
        # pred_labels = (tmp_pred > 0.5).astype(int)
        cm = confusion_matrix(tmp_gt, pred_labels).ravel()
        
        # Handle different sizes of confusion matrix
        if len(cm) == 1:
            # Only one class present in predictions
            if pred_labels.sum() == 0:  # Only negative class predicted
                tn, fp, fn, tp = cm[0], 0, 0, 0
            else:                       # Only positive class predicted
                tn, fp, fn, tp = 0, 0, 0, cm[0]
        else:
            tn, fp, fn, tp = cm

        # Calculate Sensitivity (True Positive Rate)
        sensitivity = tp / (tp + fn) if (tp + fn) > 0 else 0
        sensitivities.append(sensitivity)
        
        # Calculate Specificity (True Negative Rate)
        specificity = tn / (tn + fp) if (tn + fp) > 0 else 0
        specificities.append(specificity)

        f1s = f1_score(tmp_gt, pred_labels)
        f1.append(f1s)
    
    # Convert lists to numpy arrays
    rocaucs = np.array(rocaucs)
    sensitivities = np.array(sensitivities)
    specificities = np.array(specificities)
    f1 = np.array(f1)
    auprcs = np.array(auprcs)  # Step 4: Compute mean AUPRC

    # Calculate means for each metric
    mean_rocauc = np.mean(rocaucs)
    mean_auprc = np.mean(auprcs)  # Step 4: Compute mean AUPRC

    # Step 5: Update return statement
    return mean_rocauc, rocaucs, sensitivities, specificities, f1, auprcs, optimal_thresholds


def my_eval_new(gt, pred):
    thresh = 0.5
    n_task = gt.shape[1]
    res = []

    for i in range(n_task):
        tmp_res = []
        tmp_gt = gt[:, i]
        tmp_pred = pred[:, i]
        
        tmp_gt = np.nan_to_num(tmp_gt, nan=0)  # 
        tmp_pred = np.nan_to_num(tmp_pred, nan=0)  # 
        
        tmp_pred_binary = np.array(tmp_pred > thresh, dtype=float)

        try:
            tmp_res.append(roc_auc_score(tmp_gt, tmp_pred))
        except Exception as e:
            tmp_res.append(-1.0)
        

        res.append(tmp_res)
    
    res = np.array(res)
    return np.mean(res, axis=0), res[:,0]

def my_eval(gt, pred):
    """
    gt, pred are from multi-task
    
    Returns:
    - Overall mean of the metrics across all tasks
    - Per-metric mean across all tasks (as a list)
    - All metrics per task in a columnar format
    """
    thresh = 0.5

    n_task = gt.shape[1]
    # Initialize lists for each metric
    rocaucs = []
    sensitivities = []
    specificities = []
    for i in range(n_task):
        tmp_gt = gt[:, i]
        tmp_pred = pred[:, i]
        tmp_gt = np.nan_to_num(tmp_gt, nan=0)  # 
        tmp_pred = np.nan_to_num(tmp_pred, nan=0)  # 
        # ROC-AUC
        try:
            rocaucs.append(roc_auc_score(tmp_gt, tmp_pred))
        except:
            rocaucs.append(0.0)

        # Sensitivity and Specificity
        pred_labels = (tmp_pred > thresh).astype(int)
        cm = confusion_matrix(tmp_gt, pred_labels).ravel()
        
        # Handle different sizes of confusion matrix
        if len(cm) == 1:
            # Only one class present in predictions
            if pred_labels.sum() == 0:  # Only negative class predicted
                tn, fp, fn, tp = cm[0], 0, 0, 0
            else:                       # Only positive class predicted
                tn, fp, fn, tp = 0, 0, 0, cm[0]
        else:
            tn, fp, fn, tp = cm
        # Calculate Sensitivity (True Positive Rate)
        sensitivity = tp / (tp + fn) if (tp + fn) > 0 else 0
        sensitivities.append(sensitivity)
        
        # Calculate Specificity (True Negative Rate)
        specificity = tn / (tn + fp) if (tn + fp) > 0 else 0
        specificities.append(specificity)

    # Convert lists to numpy arrays for easier mean calculation and handling
    rocaucs = np.array(rocaucs)
    sensitivities = np.array(sensitivities)
    specificities = np.array(specificities)

    # Calculate means for each metric
    mean_rocauc = np.mean(rocaucs)

    return mean_rocauc, rocaucs, sensitivities, specificities


def my_eval_new_with_ci(gt, pred, n_bootstrap=10, ci=0.95):
    thresh = 0.5
    n_task = gt.shape[1]
    res = []
    ci_res = []

    for i in range(n_task):
        tmp_res = []
        tmp_gt = gt[:, i]
        tmp_pred = pred[:, i]
        
        # 
        tmp_gt = np.nan_to_num(tmp_gt, nan=0)  # 
        tmp_pred = np.nan_to_num(tmp_pred, nan=0)  # 
        
        tmp_pred_binary = np.array(tmp_pred > thresh, dtype=float)

        try:
            auc_score = roc_auc_score(tmp_gt, tmp_pred)
            tmp_res.append(auc_score)
        except Exception as e:
            tmp_res.append(0.0)
        
        if tmp_res[0] != 0.0:
            lower_ci, upper_ci = bootstrap_ci(tmp_gt, tmp_pred, n_bootstrap=n_bootstrap, ci=ci)
            ci_res.append([lower_ci, upper_ci])
        else:
            ci_res.append([0.0, 0.0])

        res.append(tmp_res)
    
    res = np.array(res)
    ci_res = np.array(ci_res)
    return np.mean(res, axis=0), res[:, 0], ci_res

def get_time_str():
    return strftime("%Y%m%d_%H%M%S", gmtime())

def print_and_log(log_name, my_str):
    out = '{}|{}'.format(get_time_str(), my_str)
    print(out)
    with open(log_name, 'a') as f_log:
        print(out, file=f_log)

def save_checkpoint(state, path):
    filename = 'checkpoint_{0}_{1:.4f}.pth'.format(state['step'], state['val_auroc'])
    filename = os.path.join(path, filename)
    torch.save(state, filename)

def save_reg_checkpoint(state, path):
    filename = 'checkpoint_{0}_{1:.4f}.pth'.format(state['step'], state['mae'])
    filename = os.path.join(path, filename)
    torch.save(state, filename)


import numpy as np
from sklearn.metrics import (
    roc_auc_score, average_precision_score, confusion_matrix,
    f1_score
)

def find_optimal_thresholds(gt, pred):
    """Find optimal threshold per task based on maximizing F1."""
    if gt.ndim == 1:  # Binary case
        gt = gt.reshape(-1, 1)
        pred = pred.reshape(-1, 1)

    thresholds = []
    for i in range(gt.shape[1]):
        best_thresh = 0.5
        best_f1 = 0
        for t in np.linspace(0.0, 1.0, 101):
            pred_bin = (pred[:, i] >= t).astype(int)
            try:
                score = f1_score(gt[:, i], pred_bin)
                if score > best_f1:
                    best_f1 = score
                    best_thresh = t
            except:
                continue
        thresholds.append(best_thresh)
    return np.array(thresholds)

def binary_eval_with_dynamic_thresh(gt, pred):
    """
    Evaluates model using per-task dynamic thresholds.
    Handles both binary and multi-label input.

    Args:
        gt (np.ndarray): Ground truth, shape (N,) or (N, T)
        pred (np.ndarray): Predicted probabilities, shape (N,) or (N, T)

    Returns:
        - mean_rocauc
        - per-task rocauc
        - sensitivity
        - specificity
        - f1
        - auprc
        - precision
        - thresholds
    """

    # Reshape if binary classification
    if gt.ndim == 1:
        gt = gt.reshape(-1, 1)
        pred = pred.reshape(-1, 1)

    optimal_thresholds = find_optimal_thresholds(gt, pred)
    n_task = gt.shape[1]
    rocaucs, sensitivities, specificities = [], [], []
    f1s, auprcs, precisions = [], [], []

    for i in range(n_task):
        tmp_gt = np.nan_to_num(gt[:, i], nan=0)
        tmp_pred = np.nan_to_num(pred[:, i], nan=0)

        # ROC-AUC
        try:
            rocaucs.append(roc_auc_score(tmp_gt, tmp_pred))
        except:
            rocaucs.append(0.0)

        # AUPRC
        try:
            auprcs.append(average_precision_score(tmp_gt, tmp_pred))
        except:
            auprcs.append(0.0)

        # Binarize predictions using dynamic threshold
        pred_labels = (tmp_pred > optimal_thresholds[i]).astype(int)
        cm = confusion_matrix(tmp_gt, pred_labels).ravel()

        # Handle confusion matrix cases
        if len(cm) == 1:
            if pred_labels.sum() == 0:
                tn, fp, fn, tp = cm[0], 0, 0, 0
            else:
                tn, fp, fn, tp = 0, 0, 0, cm[0]
        elif len(cm) == 2:
            tn, fp, fn, tp = cm[0], cm[1], 0, 0
        else:
            tn, fp, fn, tp = cm

        # Sensitivity and Specificity
        sens = tp / (tp + fn) if (tp + fn) > 0 else 0
        spec = tn / (tn + fp) if (tn + fp) > 0 else 0
        sensitivities.append(sens)
        specificities.append(spec)

        # Precision
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0
        precisions.append(prec)

        # F1
        try:
            f1s.append(f1_score(tmp_gt, pred_labels))
        except:
            f1s.append(0.0)

    # Convert lists to arrays
    rocaucs = np.array(rocaucs)
    sensitivities = np.array(sensitivities)
    specificities = np.array(specificities)
    precisions = np.array(precisions)
    f1s = np.array(f1s)
    auprcs = np.array(auprcs)
    optimal_thresholds = np.array(optimal_thresholds)

    # Mean metrics
    mean_rocauc = np.mean(rocaucs)

    return mean_rocauc, rocaucs, sensitivities, specificities, f1s, auprcs, precisions, optimal_thresholds


"""
a modularized deep neural network for 1-d signal data, pytorch version
 
Shenda Hong, Mar 2020
"""

import numpy as np
from collections import Counter
from matplotlib import pyplot as plt

import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from torch.utils.data import Dataset

class MyDataset(Dataset):
    def __init__(self, data, label):
        self.data = data
        self.label = label

    def __getitem__(self, index):
        return (torch.tensor(self.data[index], dtype=torch.float), torch.tensor(self.label[index], dtype=torch.long))

    def __len__(self):
        return len(self.data)

class MyConv1dPadSame(nn.Module):
    """
    extend nn.Conv1d to support SAME padding

    input: (n_sample, in_channels, n_length)
    output: (n_sample, out_channels, (n_length+stride-1)//stride)
    """
    def __init__(self, in_channels, out_channels, kernel_size, stride, groups=1):
        super(MyConv1dPadSame, self).__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.groups = groups
        self.conv = torch.nn.Conv1d(
            in_channels=self.in_channels, 
            out_channels=self.out_channels, 
            kernel_size=self.kernel_size, 
            stride=self.stride, 
            groups=self.groups)

    def forward(self, x):
        
        net = x
        
        # compute pad shape
        in_dim = net.shape[-1]
        out_dim = (in_dim + self.stride - 1) // self.stride
        p = max(0, (out_dim - 1) * self.stride + self.kernel_size - in_dim)
        pad_left = p // 2
        pad_right = p - pad_left
        net = F.pad(net, (pad_left, pad_right), "constant", 0)
        # print(net.shape)
        net = self.conv(net)

        return net
        
class MyMaxPool1dPadSame(nn.Module):
    """
    extend nn.MaxPool1d to support SAME padding

    params:
        kernel_size: kernel size
        stride: the stride of the window. Default value is kernel_size
    
    input: (n_sample, n_channel, n_length)
    """
    def __init__(self, kernel_size):
        super(MyMaxPool1dPadSame, self).__init__()
        self.kernel_size = kernel_size
        self.max_pool = torch.nn.MaxPool1d(kernel_size=self.kernel_size)

    def forward(self, x):
        
        net = x
        
        # compute pad shape
        p = max(0, self.kernel_size - 1)
        pad_left = p // 2
        pad_right = p - pad_left
        net = F.pad(net, (pad_left, pad_right), "constant", 0)
        
        net = self.max_pool(net)
        
        return net
    
class Swish(nn.Module):
    def forward(self, x):
        return x * torch.sigmoid(x)

class BasicBlock(nn.Module):
    """
    Basic Block: 
        conv1 -> convk -> conv1

    params:
        in_channels: number of input channels
        out_channels: number of output channels
        ratio: ratio of channels to out_channels
        kernel_size: kernel window length
        stride: kernel step size
        groups: number of groups in convk
        downsample: whether downsample length
        use_bn: whether use batch_norm
        use_do: whether use dropout

    input: (n_sample, in_channels, n_length)
    output: (n_sample, out_channels, (n_length+stride-1)//stride)
    """
    def __init__(self, in_channels, out_channels, ratio, kernel_size, stride, groups, downsample, is_first_block=False, use_bn=True, use_do=True):
        super(BasicBlock, self).__init__()

        self.in_channels = in_channels
        self.out_channels = out_channels
        self.ratio = ratio
        self.kernel_size = kernel_size
        self.groups = groups
        self.downsample = downsample
        self.stride = stride if self.downsample else 1
        self.is_first_block = is_first_block
        self.use_bn = use_bn
        self.use_do = use_do

        self.middle_channels = int(self.out_channels * self.ratio)

        # the first conv, conv1
        self.bn1 = nn.BatchNorm1d(in_channels)
        self.activation1 = Swish()
        self.do1 = nn.Dropout(p=0.5)
        self.conv1 = MyConv1dPadSame(
            in_channels=self.in_channels, 
            out_channels=self.middle_channels, 
            kernel_size=1, 
            stride=1,
            groups=1)

        # the second conv, convk
        self.bn2 = nn.BatchNorm1d(self.middle_channels)
        self.activation2 = Swish()
        self.do2 = nn.Dropout(p=0.5)
        self.conv2 = MyConv1dPadSame(
            in_channels=self.middle_channels, 
            out_channels=self.middle_channels, 
            kernel_size=self.kernel_size, 
            stride=self.stride,
            groups=self.groups)

        # the third conv, conv1
        self.bn3 = nn.BatchNorm1d(self.middle_channels)
        self.activation3 = Swish()
        self.do3 = nn.Dropout(p=0.5)
        self.conv3 = MyConv1dPadSame(
            in_channels=self.middle_channels, 
            out_channels=self.out_channels, 
            kernel_size=1, 
            stride=1,
            groups=1)

        # Squeeze-and-Excitation
        r = 2
        self.se_fc1 = nn.Linear(self.out_channels, self.out_channels//r)
        self.se_fc2 = nn.Linear(self.out_channels//r, self.out_channels)
        self.se_activation = Swish()

        if self.downsample:
            self.max_pool = MyMaxPool1dPadSame(kernel_size=self.stride)

    def forward(self, x):
        
        identity = x
        
        out = x
        # the first conv, conv1
        if not self.is_first_block:
            if self.use_bn:
                out = self.bn1(out)
            out = self.activation1(out)
            if self.use_do:
                out = self.do1(out)
        out = self.conv1(out)
        
        # the second conv, convk
        if self.use_bn:
            out = self.bn2(out)
        out = self.activation2(out)
        if self.use_do:
            out = self.do2(out)
        out = self.conv2(out)
        
        # the third conv, conv1
        if self.use_bn:
            out = self.bn3(out)
        out = self.activation3(out)
        if self.use_do:
            out = self.do3(out)
        out = self.conv3(out) # (n_sample, n_channel, n_length)

        # Squeeze-and-Excitation
        se = out.mean(-1) # (n_sample, n_channel)
        se = self.se_fc1(se)
        se = self.se_activation(se)
        se = self.se_fc2(se)
        se = torch.sigmoid(se) # (n_sample, n_channel)
        out = torch.einsum('abc,ab->abc', out, se)
        
        # if downsample, also downsample identity
        if self.downsample:
            identity = self.max_pool(identity)
            
        # if expand channel, also pad zeros to identity
        if self.out_channels != self.in_channels:
            identity = identity.transpose(-1,-2)
            ch1 = (self.out_channels-self.in_channels)//2
            ch2 = self.out_channels-self.in_channels-ch1
            identity = F.pad(identity, (ch1, ch2), "constant", 0)
            identity = identity.transpose(-1,-2)
        
        # shortcut
        out += identity

        return out

class BasicStage(nn.Module):
    """
    Basic Stage:
        block_1 -> block_2 -> ... -> block_M
    """
    def __init__(self, in_channels, out_channels, ratio, kernel_size, stride, groups, i_stage, m_blocks, use_bn=True, use_do=True, verbose=False):
        super(BasicStage, self).__init__()
        
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.ratio = ratio
        self.kernel_size = kernel_size
        self.groups = groups
        self.i_stage = i_stage
        self.m_blocks = m_blocks
        self.use_bn = use_bn
        self.use_do = use_do
        self.verbose = verbose

        self.block_list = nn.ModuleList()
        for i_block in range(self.m_blocks):
            
            # first block
            if self.i_stage == 0 and i_block == 0:
                self.is_first_block = True
            else:
                self.is_first_block = False
            # downsample, stride, input
            if i_block == 0:
                self.downsample = True
                self.stride = stride
                self.tmp_in_channels = self.in_channels
            else:
                self.downsample = False
                self.stride = 1
                self.tmp_in_channels = self.out_channels
            
            # build block
            tmp_block = BasicBlock(
                in_channels=self.tmp_in_channels, 
                out_channels=self.out_channels, 
                ratio=self.ratio, 
                kernel_size=self.kernel_size, 
                stride=self.stride, 
                groups=self.groups, 
                downsample=self.downsample, 
                is_first_block=self.is_first_block,
                use_bn=self.use_bn, 
                use_do=self.use_do)
            self.block_list.append(tmp_block)

    def forward(self, x):

        out = x

        for i_block in range(self.m_blocks):
            net = self.block_list[i_block]
            out = net(out)
            if self.verbose:
                print('stage: {}, block: {}, in_channels: {}, out_channels: {}, outshape: {}'.format(self.i_stage, i_block, net.in_channels, net.out_channels, list(out.shape)))
                print('stage: {}, block: {}, conv1: {}->{} k={} s={} C={}'.format(self.i_stage, i_block, net.conv1.in_channels, net.conv1.out_channels, net.conv1.kernel_size, net.conv1.stride, net.conv1.groups))
                print('stage: {}, block: {}, convk: {}->{} k={} s={} C={}'.format(self.i_stage, i_block, net.conv2.in_channels, net.conv2.out_channels, net.conv2.kernel_size, net.conv2.stride, net.conv2.groups))
                print('stage: {}, block: {}, conv1: {}->{} k={} s={} C={}'.format(self.i_stage, i_block, net.conv3.in_channels, net.conv3.out_channels, net.conv3.kernel_size, net.conv3.stride, net.conv3.groups))

        return out

class Net1D(nn.Module):
    """
    
    Input:
        X: (n_samples, n_channel, n_length)
        Y: (n_samples)
        
    Output:
        out: (n_samples)
        
    params:
        in_channels
        base_filters
        filter_list: list, filters for each stage
        m_blocks_list: list, number of blocks of each stage
        kernel_size
        stride
        groups_width
        n_stages
        n_classes
        use_bn
        use_do

    """

    def __init__(self, in_channels, base_filters, ratio, filter_list, m_blocks_list, kernel_size, stride, groups_width, n_classes, use_bn=True, use_do=True, return_features=False, verbose=False):
        super(Net1D, self).__init__()
        
        self.in_channels = in_channels
        self.base_filters = base_filters
        self.ratio = ratio
        self.filter_list = filter_list
        self.m_blocks_list = m_blocks_list
        self.kernel_size = kernel_size
        self.stride = stride
        self.groups_width = groups_width
        self.n_stages = len(filter_list)
        self.n_classes = n_classes
        self.use_bn = use_bn
        self.use_do = use_do
        self.return_features = return_features
        self.verbose = verbose

        # first conv
        self.first_conv = MyConv1dPadSame(
            in_channels=in_channels, 
            out_channels=self.base_filters, 
            kernel_size=self.kernel_size, 
            stride=2)
        self.first_bn = nn.BatchNorm1d(base_filters)
        self.first_activation = Swish()

        # stages
        self.stage_list = nn.ModuleList()
        in_channels = self.base_filters
        for i_stage in range(self.n_stages):

            out_channels = self.filter_list[i_stage]
            m_blocks = self.m_blocks_list[i_stage]
            tmp_stage = BasicStage(
                in_channels=in_channels, 
                out_channels=out_channels, 
                ratio=self.ratio, 
                kernel_size=self.kernel_size, 
                stride=self.stride, 
                groups=out_channels//self.groups_width, 
                i_stage=i_stage,
                m_blocks=m_blocks, 
                use_bn=self.use_bn, 
                use_do=self.use_do, 
                verbose=self.verbose)
            self.stage_list.append(tmp_stage)
            in_channels = out_channels

        # final prediction
        self.dense = nn.Linear(in_channels, n_classes)
    """        
    def forward(self, x):
        
        out = x
        
        # first conv
        out = self.first_conv(out)
        if self.use_bn:
            out = self.first_bn(out)
        out = self.first_activation(out)
        
        # stages
        for i_stage in range(self.n_stages):
            net = self.stage_list[i_stage]
            out = net(out)

        # final prediction
        deep_features = out.mean(-1)
        out = self.dense(deep_features)

        if self.return_features:
            return out, deep_features
        else:
            return out
    """
    def forward(self, x):
        out = x
    
        # first conv
        out = self.first_conv(out)
        if self.use_bn:
            out = self.first_bn(out)
        out = self.first_activation(out)
    
        # stages
        for i_stage in range(self.n_stages):
            net = self.stage_list[i_stage]
            out = net(out)
    
        # final prediction
        deep_features = out.mean(-1)
    
        # ✅ Move features to same device as the dense layer (GPU)
        deep_features = deep_features.to(self.dense.weight.device)
    
        out = self.dense(deep_features)
    
        if self.return_features:
            return out, deep_features
        else:
            return out


def ft_12lead_ECGFounder_categorical(device, pth, n_classes=4, linear_prob=False):
    model = Net1D(
        in_channels=12, 
        base_filters=64,
        ratio=1, 
        filter_list=[64,160,160,400,400,1024,1024],
        m_blocks_list=[2,2,2,3,3,4,4],
        kernel_size=16, 
        stride=2, 
        groups_width=16,
        verbose=False, 
        use_bn=False,
        use_do=False,
        n_classes=n_classes
    )

    # Load checkpoint
    checkpoint = torch.load(pth, map_location='cpu')
    state_dict = checkpoint['state_dict'] if isinstance(checkpoint, dict) and 'state_dict' in checkpoint else checkpoint

    # Load pretrained weights except classifier
    filtered_state_dict = {k: v for k, v in state_dict.items() if not k.startswith('dense.')}
    model.load_state_dict(filtered_state_dict, strict=False)

    # Replace final classifier
    model.dense = nn.Linear(model.dense.in_features, n_classes)

    # Freeze all layers except the last
    if linear_prob:
        for name, param in model.named_parameters():
            if 'dense' not in name:
                param.requires_grad = False
    """
    # Freeze everything except the last 3 layers if linear_prob=True
    if linear_prob:
        # Get all layer names in order
        layer_names = [name for name, _ in model.named_parameters()]

        # Select last 3 unique layer groups
        # (e.g., blocks at the end + dense)
        unfreeze_layers = set(layer_names[-6:])  # adjust if layers have multiple params (weight, bias)
        
        for name, param in model.named_parameters():
            # Freeze unless in last 3 layers
            param.requires_grad = any(layer in name for layer in list(unfreeze_layers))
    """

    model = model.to(device)
    return model



def ft_12lead_ECGFounder(device, pth, n_classes, linear_prob=False):
    model = Net1D(
        in_channels=12, 
        base_filters=64,
        ratio=1, 
        filter_list=[64,160,160,400,400,1024,1024],
        m_blocks_list=[2,2,2,3,3,4,4],
        kernel_size=16, 
        stride=2, 
        groups_width=16,
        verbose=False, 
        use_bn=False,
        use_do=False,
        n_classes=n_classes
    )

    # Load checkpoint on CPU to avoid large transfer
    checkpoint = torch.load(pth, map_location='cpu')
        # If checkpoint contains 'state_dict', extract it, else assume checkpoint is the state_dict
    if isinstance(checkpoint, dict) and 'state_dict' in checkpoint:
        state_dict = checkpoint['state_dict']
    else:
        state_dict = checkpoint
    #state_dict = checkpoint['state_dict']

    # Ignore last layer weights
    #state_dict = {k: v for k, v in state_dict.items() if not k.startswith('dense.')}
    filtered_state_dict = {k: v for k, v in state_dict.items() if not k.startswith('dense.')}


    model.load_state_dict(filtered_state_dict, strict=False)


    # Replace last layer and move full model to GPU
    model.dense = nn.Linear(model.dense.in_features, n_classes)

    # Freeze all layers except the last
    if linear_prob:
        for name, param in model.named_parameters():
            if 'dense' not in name:
                param.requires_grad = False

    # ✅ Now move the WHOLE model to GPU
    model = model.to(device)

    return model




def ft_12lead_ECGFounder_ordinal(device, pth, n_classes, linear_prob=False):
    model = Net1D(
        in_channels=12, 
        base_filters=64,
        ratio=1, 
        filter_list=[64,160,160,400,400,1024,1024],
        m_blocks_list=[2,2,2,3,3,4,4],
        kernel_size=16, 
        stride=2, 
        groups_width=16,
        verbose=False, 
        use_bn=False,
        use_do=False,
        n_classes=n_classes
    )

    # Load checkpoint on CPU to avoid large transfer
    checkpoint = torch.load(pth, map_location='cpu')
        # If checkpoint contains 'state_dict', extract it, else assume checkpoint is the state_dict
    if isinstance(checkpoint, dict) and 'state_dict' in checkpoint:
        state_dict = checkpoint['state_dict']
    else:
        state_dict = checkpoint
    #state_dict = checkpoint['state_dict']

    # Ignore last layer weights
    #state_dict = {k: v for k, v in state_dict.items() if not k.startswith('dense.')}
    filtered_state_dict = {k: v for k, v in state_dict.items() if not k.startswith('dense.')}


    model.load_state_dict(filtered_state_dict, strict=False)

    # Replace last layer and move full model to GPU
    #model.dense = nn.Linear(model.dense.in_features, n_classes)

    model.dense = CoralLayer(model.dense.in_features, n_classes)

    # Freeze all layers except the last
    if linear_prob:
        for name, param in model.named_parameters():
            if 'dense' not in name:
                param.requires_grad = False

    # ✅ Now move the WHOLE model to GPU
    model = model.to(device)

    return model


def evaluate_model(model, dataloader, device, eval_name="Validation"):
    """
    Run evaluation on given dataloader (validation or test).
    Returns metrics and threshold.
    """
    model.eval()
    prog_iter = tqdm(dataloader, desc=eval_name, leave=True)
    all_gt, all_pred_prob = [], []

    with torch.no_grad():
        for batch_idx, batch in enumerate(prog_iter):
            input_x, input_y = tuple(t.to(device) for t in batch)
            input_y = input_y.squeeze(-1)  # FIX HERE
            logits = model(input_x)
            pred = torch.sigmoid(logits)

            all_pred_prob.append(pred.cpu().numpy())
            all_gt.append(input_y.cpu().numpy())

    all_pred_prob = np.concatenate(all_pred_prob)
    all_gt = np.concatenate(all_gt)

    res, res_auroc, res_sens, res_spec, res_f1, res_auprc, res_ppv, thre = binary_eval_with_dynamic_thresh(
        all_gt, all_pred_prob
    )

    print("Val auroc:")
    print(res_auroc)
    print("Val AUPRC:")
    print(res_auprc)

    return all_gt, all_pred_prob