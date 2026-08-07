import argparse
import sys
import os
import shutil
import json
import random
import math
import time
import warnings
from collections import Counter, OrderedDict
from time import gmtime, strftime

import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from matplotlib import pyplot as plt  # keep only one alias
from tqdm import tqdm
import psutil
import yaml
import h5py
import umap
import cleanlab
from cleanlab.filter import find_label_issues
from cleanlab.rank import get_label_quality_scores
from cleanlab.outlier import OutOfDistribution
import coral_ordinal as coral
from scipy import signal

import tensorflow as tf
from tensorflow.keras.models import Model

from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.utils import resample
from sklearn.metrics import (
    accuracy_score,
    roc_auc_score,
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
    confusion_matrix,
    balanced_accuracy_score,
    roc_curve,
    auc,
    precision_recall_curve,
    ConfusionMatrixDisplay,
)

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader

from src.models.utils import get_best_hyperparameters
from src.models.model import (
    build_inception_model,
    build_convNeXt_model,
    build_xresnet101,
)
from src.models.model_new import *
from src.models.optimizers import *
from src.models.losses import (
    AsymmetricFocalLossMultiLabel,
    AsymmetricFocalLoss
)
from src.models.foundation_model import (
    ft_12lead_ECGFounder,
    binary_eval_with_dynamic_thresh,
    evaluate_model
)
from src.models.train_model import run_training

from src.data.ecg.preprocess import (
    exclude_flat_ecgs,
    process_ecg_signals,
    read_label_file,
    ecg_id_to_df,
    merge_labels_and_ecg_id,
    inclusion_exclusion,
    inclusion_exclusion_new,
    read_config_file,
    load_data,
    preprocess_labels,
    parse_csv,
)
from src.data.ecg.load_data import (
    load_ecg,
    BalancedBatchGeneratorECG,
    BalancedBatchGeneratorBinary,
    batch_generator,
    generate_data,
    read_cv_file,
    ECGDataset,
)
from src.data.ecg.augmentation import (
    scale_pr_patient_pr_lead,
    minmax_scale_pr_patient_pr_lead,
    scale_all_signals,
    standardize_ecg_signals,
    myscaler,
    preprocess_signals,
    scheduler,
    create_ecg_dataloader,
    random_shift_ecg_numpy,
    augment_ecg_batch,
    add_noise,
    remove_baseline_wander,
    scale_signals,
    notch_filter,
    lowpass_filter,
)
from src.data.labels.metrics import compute_metrics
from src.visualization.visualize import (
    plot_12_lead_ecg,
    plot_roc,
    plot_pr,
    plot_confusion_matrix,
    plot_heatmap_cm
)
SEED = 1
np.random.seed(SEED)
random.seed(SEED)
torch.manual_seed(SEED)
torch.cuda.manual_seed(SEED)

import wandb

os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'  # Suppress TF warnings

def log_confusion_matrix(all_labels, all_preds, fold_idx, epoch=None):
    cm = confusion_matrix(all_labels, all_preds)

    fig, ax = plt.subplots(figsize=(5,5))
    sns.heatmap(cm, annot=True, fmt=".2f", cmap="Blues",
                xticklabels=[f"Class {i}" for i in range(cm.shape[0])],
                yticklabels=[f"Class {i}" for i in range(cm.shape[0])],
                ax=ax)
    ax.set_xlabel("Predicted label")
    ax.set_ylabel("True label")
    ax.set_title(f"Fold {fold_idx} Confusion Matrix (Epoch {epoch})")
    plt.tight_layout()
    wandb.log({f"confusion_matrix/fold_{fold_idx}": wandb.Image(fig), "epoch": epoch})
    plt.close(fig)

def save_checkpoint(state, path):
    filename = 'checkpoint_{0}_{1:.4f}.pth'.format(state['step'], state['val_auroc'])
    filename = os.path.join(path, filename)
    torch.save(state, filename)


def unfreeze_by_keywords(model, keywords):
    """
    Unfreeze layers whose names contain any of the keywords.
    Always keep dense/CoralLayer trainable.
    """
    # Unfreeze CoralLayer
    for param in model.dense.parameters():
        param.requires_grad = True

    # Unfreeze selected layers
    for name, param in model.named_parameters():
        if any(k in name for k in keywords):
            param.requires_grad = True

def print_trainable_params(model):
    total_params = 0
    trainable_params = 0

    print("\nTrainable parameters:")
    for name, param in model.named_parameters():
        num_params = param.numel()
        total_params += num_params
        if param.requires_grad:
            trainable_params += num_params


    print(f"\nTotal parameters: {total_params:,}")
    print(f"Trainable parameters: {trainable_params:,} ({100*trainable_params/total_params:.2f}%)")


def get_cv_pred_probs(X, y, device, pth, n_classes, batch_size,
                      gamma_pos, gamma_neg, alpha, n_splits=5):
    """K-fold CV to produce out-of-sample predicted probabilities required by cleanlab."""
    y_flat = y.flatten()
    n_samples = len(X)
    pred_probs = np.zeros((n_samples, 2))  # columns: [prob_class0, prob_class1]

    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=SEED)

    for fold, (tr_idx, val_idx) in enumerate(skf.split(np.zeros(n_samples), y_flat)):
        print(f"  Cleanlab CV fold {fold + 1}/{n_splits}...")

        fold_model = ft_12lead_ECGFounder(device, pth, n_classes, linear_prob=True)
        fold_criterion = AsymmetricFocalLossMultiLabel(
            gamma_pos=gamma_pos, gamma_neg=gamma_neg, alpha=alpha
        )
        fold_optimizer = optim.Adam(fold_model.parameters(), lr=1e-3, weight_decay=1e-5)

        tr_loader = DataLoader(
            ECGDataset(X[tr_idx], y[tr_idx]),
            batch_size=batch_size, shuffle=True, num_workers=0
        )
        val_loader = DataLoader(
            ECGDataset(X[val_idx], y[val_idx]),
            batch_size=batch_size, shuffle=False, num_workers=0
        )

        fold_model.train()
        for _ in range(2):
            for bx, by in tr_loader:
                bx, by = bx.to(device), by.to(device).squeeze(-1)
                loss = fold_criterion(fold_model(bx), by)
                fold_optimizer.zero_grad()
                loss.backward()
                fold_optimizer.step()

        fold_model.eval()
        fold_probs = []
        with torch.no_grad():
            for bx, _ in val_loader:
                p = torch.sigmoid(fold_model(bx.to(device))).cpu().numpy().flatten()
                fold_probs.extend(p)

        p1 = np.array(fold_probs)
        pred_probs[val_idx, 1] = p1
        pred_probs[val_idx, 0] = 1.0 - p1

        del fold_model
        torch.cuda.empty_cache()

    return pred_probs


def extract_latent_features(model, dataloader, device):
    """Collect pre-classification feature vectors via a forward hook on model.dense."""
    features = []

    def _hook(module, inp, out):
        features.append(inp[0].detach().cpu().numpy())

    handle = model.dense.register_forward_hook(_hook)
    model.eval()
    with torch.no_grad():
        for batch in dataloader:
            x, _ = tuple(t.to(device) for t in batch)
            model(x)
    handle.remove()
    return np.concatenate(features, axis=0)


# Parse arguments.
def get_parser():
    description = 'Train model(s).'
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument('-l', '--train_labels', type=str, required=True)
    parser.add_argument('-t', '--test_labels', type=str, required=True)
    parser.add_argument('-c', '--cv_files', type=str, required=True)
    parser.add_argument('-d', '--data_folder', type=str, required=True)
    return parser

# Run the code.
def run(args):

    print("Free mem: ", psutil.virtual_memory())
    EPOCHS = 2
    BATCH_SIZE = 32
    LEARNING_RATE = 1e-3
    RMV_BLW = True
    STD_SCALE = False
    NOTCH_FILTER = True
    LOW_PASS = True
    MINMAX_SCALE = False
    FS = 500
    TIME = 10
    ECG_LEN = int(FS * 10)
    TASK = "task6"
    GAMMA_POSITIVE = 0.5
    GAMMA_NEGATIVE = 0.5
    ALPHA = 0.4
    ECG_SAMPLE_PLOT = 102
    DATASET_DATE = "2026-02-16"


    params = {
        "Epochs": EPOCHS, "Batch size": BATCH_SIZE, "Learning rate": LEARNING_RATE,
        "Remove baseline wander": RMV_BLW, "Notch filter": NOTCH_FILTER,
        "Lowpass filter": LOW_PASS, "MinMaxScaling": MINMAX_SCALE,
        "Sampling frequency": FS, "Dataset date": DATASET_DATE, "Task": TASK,
    }
    loss_params = {
        "Loss": "AsymmetricFocalLossMultiLabel",
        "Gamma_positive": GAMMA_POSITIVE, "Gamma_negative": GAMMA_NEGATIVE, "Alpha": ALPHA,
    }
    wandb.init(
        project="AIECG-MI",
        config={**params, **{f"loss_{k}": v for k, v in loss_params.items()}, "Test_data": True}
    )

    df_train = read_label_file(args.train_labels)
    df_test = read_label_file(args.test_labels)

    train_name = "train_ecgs_all"
    test_name = "test_ecgs"

    train_path = "./data/processed/" + train_name + "_" + str(FS) + "hz.npy"
    test_path = "./data/processed/" + test_name + "_" + str(FS) + "hz.npy"

    _ = load_ecg(args.data_folder, df_train["jobID"], FS, name=train_name)
    _ = load_ecg(args.data_folder, df_test["jobID"], FS, name=test_name)

    jobid_train = df_train["jobID"]
    jobid_test = df_test["jobID"]

    print("lenght job id (train): ", jobid_train.shape[0])
    print("lenght unique job id (train): ", jobid_train.nunique())

    print("lenght job id (test): ", jobid_test.shape[0])
    print("lenght unique job id (test): ", jobid_test.nunique())

    jobid_train = np.asarray(jobid_train)
    jobid_test = np.asarray(jobid_test)

    X_train = np.load(train_path)
    X_test = np.load(test_path)

    print(f"Total number of ECGs in train set: {X_train.shape[0]}")
    print(f"Total number of ECGs in val set: {X_test.shape[0]}")

    X_train, jobid_train, df_train = inclusion_exclusion_new(X_train, jobid_train, df_train, TASK)
    X_test, jobid_test, df_test = inclusion_exclusion_new(X_test, jobid_test, df_test, TASK)

    # Guard against X/df length mismatch (e.g. stale .npy from a different dataset version)
    if len(X_train) != len(df_train):
        min_n = min(len(X_train), len(df_train))
        print(f"WARNING: X_train ({len(X_train)}) and df_train ({len(df_train)}) length mismatch — truncating to {min_n}")
        X_train = X_train[:min_n]
        jobid_train = jobid_train[:min_n]
        df_train = df_train.iloc[:min_n]
    if len(X_test) != len(df_test):
        min_n = min(len(X_test), len(df_test))
        print(f"WARNING: X_test ({len(X_test)}) and df_test ({len(df_test)}) length mismatch — truncating to {min_n}")
        X_test = X_test[:min_n]
        jobid_test = jobid_test[:min_n]
        df_test = df_test.iloc[:min_n]


    print(f"Total number of ECGs in train set (after exclusions): {X_train.shape[0]}")
    print(f"Total number of ECGs in val set (after exclusions): {X_test.shape[0]}")
    #print(f"Total number of ECGs in test set (after exclusions): {X_test.shape[0]}")

    #plot_12_lead_ecg(X_train[ECG_SAMPLE_PLOT,:,:], sampling_rate=FS, description="before_preprocessing")

    if RMV_BLW == True:
        print("Removing baseline wander..")
        X_train = remove_baseline_wander(X_train, fs = FS)
        X_test = remove_baseline_wander(X_test, fs = FS)
        plot_12_lead_ecg(X_train[ECG_SAMPLE_PLOT,:,:], sampling_rate=FS, description="baseline_removal")

    if NOTCH_FILTER == True:
        print("Applying notch filter..")
        X_train = notch_filter(X_train)
        X_test = notch_filter(X_test)
        plot_12_lead_ecg(X_train[ECG_SAMPLE_PLOT,:,:], sampling_rate=FS, description="notch_filter")

    if LOW_PASS == True:
        print("Applying low pass filter..")
        #X_train = safe_lowpass_filter(X_train)
        X_train = lowpass_filter(X_train)
        #X_test = safe_lowpass_filter(X_test)
        X_test = lowpass_filter(X_test)
        plot_12_lead_ecg(X_train[ECG_SAMPLE_PLOT,:,:], sampling_rate=FS, description="lowpass_filter")

    if STD_SCALE == True:
        print("Applying standard scaler..")
        X_train = scale_pr_patient_pr_lead(X_train)
        X_test = scale_pr_patient_pr_lead(X_test)
        #X_train, X_test = scale_signals(X_train, X_test, "./models/scaler/" + model_str)
        plot_12_lead_ecg(X_train[ECG_SAMPLE_PLOT,:,:], sampling_rate=FS, description="std_scale")

    if MINMAX_SCALE == True:
        print("Applying MinMax scaler..")
        X_train = minmax_scale_pr_patient_pr_lead(X_train)
        X_test = minmax_scale_pr_patient_pr_lead(X_test)
        #X_train, X_test = scale_signals(X_train, X_test, "./models/scaler/" + model_str)
        plot_12_lead_ecg(X_train[ECG_SAMPLE_PLOT,:,:], sampling_rate=FS, description="minmax_scale")



    y_train = df_train["label"]
    y_test = df_test["label"]
    y_test_unprocessed_labels = y_test.copy()
    y_test_unprocessed_labels = y_test_unprocessed_labels.reset_index()

    y_test_info = df_test[["checked_bangin","Indikasjon"]].reset_index()
    print("y_test_info:", y_test_info.shape)
    #y_test = df_test["label"]

    y_train_orig = np.asarray(y_train)
    y_test_orig  = np.asarray(y_test)

    y_train = preprocess_labels(y_train, TASK)
    y_test = preprocess_labels(y_test, TASK)
    #y_test = preprocess_labels(y_test, TASK)
    #plot_12_lead_ecg(X_train[ECG_SAMPLE_PLOT,:,:], sampling_rate=FS, description="signal_quality_check")

    #X_train, y_train = exclude_flat_ecgs(X_train, y_train)
    #X_test, y_test = exclude_flat_ecgs(X_test, y_test)


    if (TASK == "task5"):
        y_train = tf.keras.utils.to_categorical(y_train)
        y_test = tf.keras.utils.to_categorical(y_test)


    print(X_train.shape)
    print(y_train.shape)

    print("Klasser trening :",np.unique(y_train, return_counts=True))
    print("Klasser test :",np.unique(y_test, return_counts=True))

    y_train = np.asarray(y_train)
    y_test  = np.asarray(y_test)
    y_train = np.expand_dims(y_train, 1)
    y_test  = np.expand_dims(y_test,  1)
    n_classes = y_train.shape[1]

    weight_decay = 1e-5
    early_stop_lr = 1e-5
    device = torch.device('cuda:0')
    pth = './12_lead_ECGFounder.pth'

    CLEANLAB_FILTER = True
    if CLEANLAB_FILTER:
        _cl_kwargs = dict(
            device=device, pth=pth, n_classes=n_classes, batch_size=BATCH_SIZE,
            gamma_pos=GAMMA_POSITIVE, gamma_neg=GAMMA_NEGATIVE, alpha=ALPHA,
        )

        print("\nRunning cleanlab label-noise detection on train set (5-fold CV)...")
        cv_pred_probs_train = get_cv_pred_probs(X_train, y_train, **_cl_kwargs)
        train_labels_flat = y_train.flatten().astype(int)
        train_quality_scores = get_label_quality_scores(train_labels_flat, cv_pred_probs_train)
        train_issue_idx = find_label_issues(
            labels=train_labels_flat,
            pred_probs=cv_pred_probs_train,
            return_indices_ranked_by="self_confidence",
        )
        train_remove_idx = train_issue_idx[y_train_orig[train_issue_idx] != 3]
        n_train_issues = len(train_issue_idx)
        n_train_removed = len(train_remove_idx)
        pct_train = 100.0 * n_train_issues / len(y_train)
        print(f"Cleanlab flagged {n_train_issues} train label issues ({pct_train:.1f}%) — removing {n_train_removed} (class 3 kept).")
        removed_train_orig = y_train_orig[train_issue_idx]
        for cls in sorted(np.unique(y_train_orig)):
            n_cls = int(np.sum(removed_train_orig == cls))
            pct_cls = 100.0 * n_cls / n_train_issues if n_train_issues > 0 else 0.0
            kept = " (kept in dataset)" if cls == 3 else ""
            print(f"    Class {cls}: {n_cls} flagged ({pct_cls:.1f}% of flagged){kept}")
        wandb.log({"cleanlab_train_label_issues": n_train_issues, "cleanlab_train_label_issues_pct": pct_train,
                   "cleanlab_train_removed": n_train_removed})

        df_train_issues = pd.DataFrame({
            "jobid":                jobid_train[train_issue_idx],
            "class":                y_train_orig[train_issue_idx],
            "predicted_proba":      cv_pred_probs_train[train_issue_idx, 1],
            "true_label":           train_labels_flat[train_issue_idx],
            "cleanlab_issue_value": train_quality_scores[train_issue_idx],
            "Indikasjon":           df_train["Indikasjon"].values[train_issue_idx],
            "removed":              y_train_orig[train_issue_idx] != 3,
            "split":                "train",
        })

        X_train_issues = X_train[train_issue_idx]

        train_clean_mask = np.ones(len(y_train), dtype=bool)
        train_clean_mask[train_remove_idx] = False
        X_train      = X_train[train_clean_mask]
        y_train      = y_train[train_clean_mask]
        y_train_orig = y_train_orig[train_clean_mask]
        jobid_train  = jobid_train[train_clean_mask]
        print(f"Train size after filtering: {X_train.shape[0]}")

        print("\nRunning cleanlab label-noise detection on test set (5-fold CV)...")
        cv_pred_probs_test = get_cv_pred_probs(X_test, y_test, **_cl_kwargs)
        test_labels_flat = y_test.flatten().astype(int)
        test_quality_scores = get_label_quality_scores(test_labels_flat, cv_pred_probs_test)
        test_issue_idx = find_label_issues(
            labels=test_labels_flat,
            pred_probs=cv_pred_probs_test,
            return_indices_ranked_by="self_confidence",
        )
        test_remove_idx = test_issue_idx[y_test_orig[test_issue_idx] != 3]
        n_test_issues = len(test_issue_idx)
        n_test_removed = len(test_remove_idx)
        pct_test = 100.0 * n_test_issues / len(y_test)
        print(f"Cleanlab flagged {n_test_issues} test label issues ({pct_test:.1f}%) — removing {n_test_removed} (class 3 kept).")
        removed_test_orig = y_test_orig[test_issue_idx]
        for cls in sorted(np.unique(y_test_orig)):
            n_cls = int(np.sum(removed_test_orig == cls))
            pct_cls = 100.0 * n_cls / n_test_issues if n_test_issues > 0 else 0.0
            kept = " (kept in dataset)" if cls == 3 else ""
            print(f"    Class {cls}: {n_cls} flagged ({pct_cls:.1f}% of flagged){kept}")
        wandb.log({"cleanlab_test_label_issues": n_test_issues, "cleanlab_test_label_issues_pct": pct_test,
                   "cleanlab_test_removed": n_test_removed})

        df_test_issues = pd.DataFrame({
            "jobid":                jobid_test[test_issue_idx],
            "class":                y_test_orig[test_issue_idx],
            "predicted_proba":      cv_pred_probs_test[test_issue_idx, 1],
            "true_label":           test_labels_flat[test_issue_idx],
            "cleanlab_issue_value": test_quality_scores[test_issue_idx],
            "Indikasjon":           df_test["Indikasjon"].values[test_issue_idx],
            "removed":              y_test_orig[test_issue_idx] != 3,
            "split":                "test",
        })

        issues_path = "./reports/test_results/final_dataset/label_issues_180426.csv"
        os.makedirs(os.path.dirname(issues_path), exist_ok=True)
        pd.concat([df_train_issues, df_test_issues], ignore_index=True).to_csv(issues_path, index=False)
        print(f"Saved label issues CSV to {issues_path}")

        X_all_issues = np.concatenate([X_train_issues, X_test[test_issue_idx]], axis=0)
        npy_path = "./reports/test_results/final_dataset/label_issues.npy"
        np.save(npy_path, X_all_issues)
        print(f"Saved {X_all_issues.shape[0]} issue ECGs to {npy_path}")

        test_clean_mask = np.ones(len(y_test), dtype=bool)
        test_clean_mask[test_remove_idx] = False
        X_test_clean = X_test[test_clean_mask]
        y_test_clean = y_test[test_clean_mask]
        print(f"Clean test size: {X_test_clean.shape[0]} / {X_test.shape[0]}")
    else:
        test_clean_mask = np.ones(len(y_test), dtype=bool)
        X_test_clean = X_test
        y_test_clean = y_test

    saved_dir = './eval/'
    os.makedirs('./eval/', exist_ok=True)
    model = ft_12lead_ECGFounder(device, pth, n_classes, linear_prob=True)


    train_dataset = ECGDataset(X_train, y_train)
    trainloader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=0  # 🔥 Important to avoid fork + JAX issue
    )

    test_dataset = ECGDataset(X_test, y_test)
    testloader = DataLoader(
        test_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0  # 🔥 Important to avoid fork + JAX issue
    )

    clean_test_dataset = ECGDataset(X_test_clean, y_test_clean)
    clean_testloader = DataLoader(
        clean_test_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0
    )

    #criterion = nn.BCEWithLogitsLoss()
    criterion = AsymmetricFocalLossMultiLabel(gamma_pos=GAMMA_POSITIVE, gamma_neg=GAMMA_NEGATIVE, alpha=ALPHA)
    epochs_schedule = [
    (2, []),                    # Stage 1: only CoralLayer
    (2, ["conv3", "conv2"]),    # Stage 2: last conv layers
    (2, ["se_fc1", "se_fc2"]),  # Stage 3: SE block
    (2, "all")                  # Stage 4: full fine-tune
    ]
    lr_schedule = [1e-2, 1e-3, 1e-4, 1e-5]
    #optimizer = optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)

    ### train model
    best_val_auroc = 0.
    step = 0
    current_lr = LEARNING_RATE
    all_res = []
    total_steps_per_epoch = len(trainloader)
    eval_steps = total_steps_per_epoch

    
    for stage, (n_epochs, keywords) in enumerate(epochs_schedule):
        if keywords == "all":
            for param in model.parameters():
                param.requires_grad = True
        else:
            unfreeze_by_keywords(model, keywords)

        optimizer = AdamMuon(model.parameters(), lr=lr_schedule[stage])
        print(f"\n--- Stage {stage+1}: Unfreezing last blocks, lr={lr_schedule[stage]} ---")
        print_trainable_params(model)

        for epoch in range(n_epochs):
            ### train
            for batch in tqdm(trainloader,desc='Training'):
                input_x, input_y = tuple(t.to(device) for t in batch)
                input_y = input_y.squeeze(-1)  # My fix
                outputs = model(input_x)
                loss = criterion(outputs, input_y)
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                step += 1

                if step % eval_steps == 0:
                    print('Epoch {} step {}'.format(epoch, step))

                    # Full test set
                    all_gt, all_pred_prob = evaluate_model(model, testloader, device, eval_name="Test")
                    res, val_auroc, res_sens, res_spec, res_f1, val_auprc, val_ppv, thre = binary_eval_with_dynamic_thresh(
                        all_gt, all_pred_prob
                    )
                    wandb.log({
                        "val_AUROC_epoch_history": val_auroc,
                        "val_AUPRC_epoch_history": val_auprc,
                    }, step=step)

                    # Cleanlab-filtered test set
                    all_gt_clean, all_pred_prob_clean = evaluate_model(model, clean_testloader, device, eval_name="Test_clean")
                    _, val_auroc_clean, _, _, _, val_auprc_clean, _, _ = binary_eval_with_dynamic_thresh(
                        all_gt_clean, all_pred_prob_clean
                    )
                    wandb.log({
                        "val_AUROC_clean_epoch_history": val_auroc_clean,
                        "val_AUPRC_clean_epoch_history": val_auprc_clean,
                    }, step=step)

                    print(f"  Full test  AUROC={float(val_auroc):.4f}  AUPRC={float(val_auprc):.4f}")
                    print(f"  Clean test AUROC={float(val_auroc_clean):.4f}  AUPRC={float(val_auprc_clean):.4f}")

                    ### save model and res
                    is_best = bool(val_auroc > best_val_auroc)
                    if is_best:
                        best_val_auroc = val_auroc
                        print('==> Saving a new val best!')
                        save_checkpoint({
                            'epoch': epoch,
                            'step': step,
                            'state_dict': model.state_dict(),
                            'optimizer': optimizer.state_dict(),
                            'val_auroc': float(val_auroc) if val_auroc is not None else 0.0,
                        }, saved_dir)

                    model.train()

        # === Reload best model before final evaluation ===
    best_checkpoint = None
    for f in os.listdir(saved_dir):
        if f.startswith("checkpoint_") and f.endswith(".pth"):
            best_checkpoint = os.path.join(saved_dir, f)
    if best_checkpoint is None:
        raise FileNotFoundError("No checkpoint found in ./eval/")

    print(f"Loading best model weights from {best_checkpoint}")
    #checkpoint = torch.load(best_checkpoint, map_location=device)
    #model.load_state_dict(checkpoint["state_dict"])
    #model.to(device)
    model.eval()

    all_gt, all_pred_prob = evaluate_model(model, testloader, device, eval_name="Test")

    # Convert to numpy arrays
    all_gt_np = np.array(all_gt).flatten()
    all_pred_prob_np = np.array(all_pred_prob).flatten()

    if len(all_pred_prob_np) != len(df_test):
        warnings.warn(
            f"Length mismatch in binary preds: {len(all_pred_prob_np)} vs df_test: {len(df_test)}"
        )

    df_test["binary_true"] = all_gt_np[: len(df_test)]
    df_test["binary_prob"] = all_pred_prob_np[: len(df_test)]

    # === Save final CSV ===
    output_path = './reports/test_results/final_dataset/test_results_binary_focal_foundation_model.csv'
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    df_test.to_csv(output_path, index=False)
    print(f"\n✅ Saved all predictions (multiclass + binary) to {output_path}")

    res, val_auroc, res_sens, res_spec, res_f1, val_auprc, val_ppv, thre = binary_eval_with_dynamic_thresh(
        all_gt, all_pred_prob
    )
    wandb.log({
        "Final_val_AUROC_class3": val_auroc,
        "Final_val_AUPRC_class3": val_auprc,
        "Final_val_Sensitivity_class3": res_sens,
        "Final_val_Specificity_class3": res_spec,
        "Final_val_Precision_class3": val_ppv,
        "Final_val_F1_class3": res_f1,
        "Final_val_threshold_class3": thre,
    })
    log_confusion_matrix(all_gt, (all_pred_prob > thre) * 1, 0, epoch)

    # === Final evaluation on cleanlab-filtered test subset ===
    all_gt_clean, all_pred_prob_clean = evaluate_model(model, clean_testloader, device, eval_name="Test_clean")
    _, auroc_c, sens_c, spec_c, f1_c, auprc_c, ppv_c, thre_c = binary_eval_with_dynamic_thresh(
        all_gt_clean, all_pred_prob_clean
    )
    wandb.log({
        "Final_clean_AUROC": auroc_c,
        "Final_clean_AUPRC": auprc_c,
        "Final_clean_Sensitivity": sens_c,
        "Final_clean_Specificity": spec_c,
        "Final_clean_Precision": ppv_c,
        "Final_clean_F1": f1_c,
        "Final_clean_threshold": thre_c,
    })
    log_confusion_matrix(all_gt_clean, (all_pred_prob_clean > thre_c) * 1, fold_idx="clean", epoch=epoch)
    print(f"\nFinal  Full test — AUROC={float(val_auroc):.4f}  AUPRC={float(val_auprc):.4f}")
    print(f"Final Clean test — AUROC={float(auroc_c):.4f}  AUPRC={float(auprc_c):.4f}  (n={len(all_gt_clean)})")

    # === UMAP of test-set latent space ===
    print("\nExtracting latent features for UMAP...")
    latent = extract_latent_features(model, testloader, device)

    print("Fitting UMAP...")
    reducer = umap.UMAP(n_components=2, random_state=SEED)
    embedding = reducer.fit_transform(latent)

    classes = sorted(np.unique(y_test_orig))
    cmap = plt.cm.get_cmap("tab10", len(classes))

    fig, ax = plt.subplots(figsize=(8, 6))
    for i, cls in enumerate(classes):
        mask = y_test_orig == cls
        ax.scatter(
            embedding[mask, 0], embedding[mask, 1],
            color=cmap(i), label=f"Class {int(cls)}",
            alpha=0.6, s=10, linewidths=0,
        )
    ax.set_title("UMAP — Test Set Latent Space")
    ax.set_xlabel("UMAP-1")
    ax.set_ylabel("UMAP-2")
    ax.legend(loc="best", markerscale=3, framealpha=0.7)
    plt.tight_layout()

    os.makedirs("./reports/figures/foundation_model/", exist_ok=True)
    umap_path = "./reports/figures/foundation_model/umap_latent_test.png"
    plt.savefig(umap_path, dpi=150)
    wandb.log({"umap_latent_test": wandb.Image(fig)})
    plt.close(fig)
    print(f"Saved UMAP to {umap_path}")

    os.makedirs("./reports/figures/foundation_model/", exist_ok=True)
    """
    roc_auc, roc_path = plot_roc(all_gt, all_pred_prob, TASK, FS)
    ap, pr_path = plot_pr(all_gt, all_pred_prob, TASK, FS)

    cm, cf_path = plot_confusion_matrix(
        all_gt, all_pred_prob, TASK, FS,
        labels=(["Controls/NOMI","OMI"], ["Controls/NOMI","OMI"]),
        title="Confusion Matrix (Threshold=0.5)"
    )
    """
    indices_nstemi = y_test_info.index[(y_test_info["Indikasjon"] == "NSTEMI") | (y_test_info["Indikasjon"] == "UAP") | (y_test_info["Indikasjon"] == "ingen")].tolist()
    indices_stemi = y_test_info.index[(y_test_info["Indikasjon"] == "STEMI") | (y_test_info["Indikasjon"] == "ingen")].tolist()


    fpr_stemi, tpr_stemi, _ = roc_curve(all_gt[indices_stemi], all_pred_prob[indices_stemi])
    roc_auc_stemi = auc(fpr_stemi, tpr_stemi)
    prc_stemi = average_precision_score(all_gt[indices_stemi], all_pred_prob[indices_stemi])
    wandb.log({"Final_val_ROC_stemi": roc_auc_stemi, "Final_val_PRC_stemi": prc_stemi})

    fpr_nstemi, tpr_nstemi, _ = roc_curve(all_gt[indices_nstemi], all_pred_prob[indices_nstemi])
    roc_auc_nstemi = auc(fpr_nstemi, tpr_nstemi)
    prc_nstemi = average_precision_score(all_gt[indices_nstemi], all_pred_prob[indices_nstemi])

    wandb.log({"Final_val_ROC_nstemi": roc_auc_nstemi, "Final_val_PRC_nstemi": prc_nstemi})
    """
    roc_auc_stemi, _ = plot_roc(all_gt[indices_stemi], all_pred_prob[indices_stemi], TASK, FS, "_STEMI")
    ap_stemi, _ = plot_pr(all_gt[indices_stemi], all_pred_prob[indices_stemi], TASK, FS, "_STEMI")

    roc_auc_nstemi, _ = plot_roc(all_gt[indices_nstemi], all_pred_prob[indices_nstemi], TASK, FS, "_NSTEMI")
    ap_nstemi, _ = plot_pr(all_gt[indices_nstemi], all_pred_prob[indices_nstemi], TASK, FS, "_NSTEMI")
    """
    #TODO: 12-lead plot func here:
    #plot_ecg_grid(missed_MI, "./reports/figures/val_mi_missed/", "missed")
    #plot_ecg_grid(correct_MI, "./reports/figures/val_mi_correct/", "correct")
    shutil.rmtree(saved_dir)

    wandb.finish()
    """
    plt.figure(figsize=(6,8))
    sns.heatmap(df_cm, annot=True, cmap="Blues", fmt="d")
    plt.title("4x2 Confusion Matrix")
    plt.ylabel("Actual")
    plt.xlabel("Predicted")
    plt.xticks([0.5,1.5],["Controls/NOMI","OMI"])
    plt.yticks([0.5,1.5,2.5,3.5],["Controls","Current routines","Urgent","Emergency"])
    plt.savefig("./reports/figures/foundation_model/CF_4x2" + TASK +  "_" + str(FS) +".png")


    indices_bangin = np.asarray(y_test_info.index[y_test_info["checked_bangin"] == 1].tolist())

    print("ROC all: ",roc_auc_score(all_gt,all_pred_prob))

    print("ROC checked by bangin: ",roc_auc_score(all_gt[indices_bangin],all_pred_prob[indices_bangin]))

    indices_checked_bangin = np.asarray(y_test_info.index[(y_test_info["checked_bangin"] == 1) | (y_test_info["Indikasjon"] == "ingen")].tolist())

    print("ROC checked by bangin: ",roc_auc_score(all_gt[indices_checked_bangin],all_pred_prob[indices_checked_bangin]))

    cm_42 = confusion_matrix(y_val_unprocessed_labels[indices_checked_bangin], y_pred[indices_checked_bangin])

    df_cm = pd.DataFrame(
        cm_42[:,:2],
        index=["actual_0","actual_1","actual_2","actual_3"],
        columns=["pred_0","pred_1"]

    )


    plt.figure(figsize=(6,8))
    sns.heatmap(df_cm, annot=True, cmap="Blues", fmt="d")
    plt.title("4x2 Confusion Matrix Checked by Bangin")
    plt.ylabel("Actual")
    plt.xlabel("Predicted")
    plt.xticks([0.5,1.5],["Controls/NOMI","OMI"])
    plt.yticks([0.5,1.5,2.5,3.5],["Controls","Current routines","Urgent","Emergency"])
    plt.savefig("./reports/figures/foundation_model/CF_4x2" + TASK +  "_" + str(FS) +"_checked_bangin.png")



    #print("indices_stemi:", indices_stemi)

    y_pred = (all_pred_prob >= 0.5).astype(int)
    #print("stemi ind GT", y_val_unprocessed_labels[indices_stemi])
    #print("stemi ind prob", y_pred[indices_stemi])

    cm_42 = confusion_matrix(y_val_unprocessed_labels[indices_stemi], y_pred[indices_stemi])
    df_cm = pd.DataFrame(
        cm_42[:,:2],
        index=["actual_0","actual_1","actual_2","actual_3"],
        columns=["pred_0","pred_1"]

    )


    plt.figure(figsize=(6,8))
    sns.heatmap(df_cm, annot=True, cmap="Blues", fmt="d")
    plt.title("4x2 Confusion Matrix STEMI")
    plt.ylabel("Actual")
    plt.xlabel("Predicted")
    plt.xticks([0.5,1.5],["Controls/NOMI","OMI"])
    plt.yticks([0.5,1.5,2.5,3.5],["Controls","Current routines","Urgent","Emergency"])
    plt.savefig("./reports/figures/foundation_model/CF_4x2" + TASK +  "_" + str(FS) +"_stemi.png")


    # ROC curve STEMI
    fpr, tpr, _ = roc_curve(all_gt[indices_stemi], all_pred_prob[indices_stemi])
    roc_auc = auc(fpr, tpr)

    plt.figure()
    plt.plot(fpr, tpr, label=f"ROC curve (AUC = {roc_auc:.2f})")
    plt.plot([0, 1], [0, 1], "k--")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("Receiver Operating Characteristic STEMI")
    plt.legend(loc="lower right")
    plt.savefig("./reports/figures/foundation_model/ROC_" + TASK + "_" + str(FS) + "_STEMI.png")

    # Precision-Recall curve
    precision, recall, _ = precision_recall_curve(all_gt[indices_stemi], all_pred_prob[indices_stemi])
    ap = average_precision_score(all_gt[indices_stemi], all_pred_prob[indices_stemi])

    plt.figure()
    plt.plot(recall, precision, label=f"PR curve (AP = {ap:.2f})")
    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.title("Precision-Recall Curve STEMI")
    plt.legend(loc="upper right")
    plt.savefig("./reports/figures/foundation_model/PRC_" + TASK +  "_" + str(FS) +"_STEMI.png")


    indices_nstemi = y_test_info.index[(y_test_info["Indikasjon"] == "NSTEMI") | (y_test_info["Indikasjon"] == "UAP") | (y_test_info["Indikasjon"] == "ingen")].tolist()

    y_pred = (all_pred_prob >= 0.5).astype(int)
    cm_42 = confusion_matrix(y_val_unprocessed_labels[indices_nstemi], y_pred[indices_nstemi])
    df_cm = pd.DataFrame(
        cm_42[:,:2],
        index=["actual_0","actual_1","actual_2","actual_3"],
        columns=["pred_0","pred_1"]

    )


    mask = (y_pred.ravel() < 0.5) & (y_val_unprocessed_labels == 3)
    missed_MI = X_val[mask]
    os.makedirs("./reports/figures/val_mi_missed/", exist_ok=True)
    for num, ecg in enumerate(missed_MI):
        fig, axes = plt.subplots(3, 4, figsize=(15, 10))
        axes = axes.flatten()  # Flatten to make it easier to iterate
        # Iterate over the 12 plots
        fig.suptitle(f"ECG occlusion missed {num}")
        for i in range(12):
            ax = axes[i]  # Current subplot

            ax.plot(ecg[:,i], "k", lw=1.0)  # Plot each line with some transparency
            ax.set_title(f"Plot {i+1}")
            ax.set_xlabel("X-axis")
            ax.set_ylabel("Y-axis")


        # Adjust layout to prevent overlap
        plt.savefig(f"./reports/figures/val_mi_missed/id_{num}.png")

    mask = (y_pred.ravel() > 0.5) & (y_val_unprocessed_labels == 3)
    correct_MI = X_val[mask]
    os.makedirs("./reports/figures/val_mi_correct/", exist_ok=True)
    for num, ecg in enumerate(correct_MI):
        fig, axes = plt.subplots(3, 4, figsize=(15, 10))
        axes = axes.flatten()  # Flatten to make it easier to iterate
        # Iterate over the 12 plots
        fig.suptitle(f"ECG occlusion missed {num}")
        for i in range(12):
            ax = axes[i]  # Current subplot

            ax.plot(ecg[:,i], "k", lw=1.0)  # Plot each line with some transparency
            ax.set_title(f"Plot {i+1}")
            ax.set_xlabel("X-axis")
            ax.set_ylabel("Y-axis")


        # Adjust layout to prevent overlap
        plt.savefig(f"./reports/figures/val_mi_correct/id_{num}.png")



    plt.figure(figsize=(6,8))
    sns.heatmap(df_cm, annot=True, cmap="Blues", fmt="d")
    plt.title("4x2 Confusion Matrix NSTEMI")
    plt.ylabel("Actual")
    plt.xlabel("Predicted")
    plt.xticks([0.5,1.5],["Controls/NOMI","OMI"])
    plt.yticks([0.5,1.5,2.5,3.5],["Controls","Current routines","Urgent","Emergency"])
    plt.savefig("./reports/figures/foundation_model/CF_4x2" + TASK +  "_" + str(FS) +"_nstemi.png")

    # ROC curve NSTEMI
    fpr, tpr, _ = roc_curve(all_gt[indices_nstemi], all_pred_prob[indices_nstemi])
    roc_auc = auc(fpr, tpr)

    plt.figure()
    plt.plot(fpr, tpr, label=f"ROC curve (AUC = {roc_auc:.2f})")
    plt.plot([0, 1], [0, 1], "k--")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("Receiver Operating Characteristic NSTEMI")
    plt.legend(loc="lower right")
    plt.savefig("./reports/figures/foundation_model/ROC_" + TASK + "_" + str(FS) + "_NSTEMI.png")

    # Precision-Recall curve
    precision, recall, _ = precision_recall_curve(all_gt[indices_nstemi], all_pred_prob[indices_nstemi])
    ap = average_precision_score(all_gt[indices_nstemi], all_pred_prob[indices_nstemi])

    plt.figure()
    plt.plot(recall, precision, label=f"PR curve (AP = {ap:.2f})")
    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.title("Precision-Recall Curve NSTEMI")
    plt.legend(loc="upper right")
    plt.savefig("./reports/figures/foundation_model/PRC_" + TASK +  "_" + str(FS) +"_NSTEMI.png")
    """


if __name__ == '__main__':
    run(get_parser().parse_args(sys.argv[1:]))
