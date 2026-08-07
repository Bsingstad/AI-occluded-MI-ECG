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
from torch.utils.data import WeightedRandomSampler, DataLoader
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
from cleanlab.outlier import OutOfDistribution
import coral_ordinal as coral
from scipy import signal

import tensorflow as tf
from tensorflow.keras.models import Model

from sklearn.model_selection import train_test_split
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
    AsymmetricFocalLoss,
    MultiClassFocalLoss
)
from src.models.foundation_model import (
    ft_12lead_ECGFounder,
    ft_12lead_ECGFounder_ordinal,
    ft_12lead_ECGFounder_categorical,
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

import neptune
from coral_pytorch.losses import coral_loss
from coral_pytorch.dataset import proba_to_label, label_to_levels, levels_from_labelbatch
import torch
import torch.nn.functional as F
from sklearn.preprocessing import label_binarize

def log_confusion_matrix(ntune, all_labels, all_preds, fold_idx, epoch=None):

    cm = confusion_matrix(all_labels, all_preds)

    # Save numeric matrix
    ntune[f"confusion_matrices/fold_{fold_idx}/data"].append(
        {"epoch": epoch, "matrix": cm.tolist()}
    )

    # Save image
    fig, ax = plt.subplots(figsize=(5,5))
    sns.heatmap(cm, annot=True, fmt=".2f", cmap="Blues",
                xticklabels=[f"Class {i}" for i in range(cm.shape[0])],
                yticklabels=[f"Class {i}" for i in range(cm.shape[0])],
                ax=ax)
    ax.set_xlabel("Predicted label")
    ax.set_ylabel("True label")
    ax.set_title(f"Fold {fold_idx} Confusion Matrix (Epoch {epoch})")
    plt.tight_layout()

    ntune[f"confusion_matrices/fold_{fold_idx}/image"].append(fig)
    plt.close(fig)

def coral_probs(logits):
    # logits: shape [batch_size, K-1]
    sig = torch.sigmoid(logits)
    # prepend 1 and append 0 for difference calculation
    prob = torch.cat([torch.ones_like(sig[:, :1]), sig], dim=1) - \
           torch.cat([sig, torch.zeros_like(sig[:, :1])], dim=1)
    return prob  # shape [batch_size, K]

os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'  # Suppress TF warnings

def save_checkpoint(state, path):
    filename = 'checkpoint_{0}_{1:.4f}.pth'.format(state['step'], state['val_auroc'])
    filename = os.path.join(path, filename)
    torch.save(state, filename)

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
    EPOCHS = 5
    BATCH_SIZE = 32
    LEARNING_RATE = 1e-3
    RMV_BLW = False
    STD_SCALE = False
    NOTCH_FILTER = False
    MINMAX_SCALE = False
    LOW_PASS = False
    FS = 500
    TIME = 10
    ECG_LEN = int(FS * 10)
    TASK = "task5"
    GAMMA_POSITIVE = 1.0
    GAMMA_NEGATIVE = 1.0
    ALPHA = 0.5
    ECG_SAMPLE_PLOT = 102
    DATASET_DATE = "2026-02-16"
    use_coral = True



    ntune = neptune.init_run(
    project="SSCP/AIECG-MI",
    api_token="eyJhcGlfYWRkcmVzcyI6Imh0dHBzOi8vYXBwLm5lcHR1bmUuYWkiLCJhcGlfdXJsIjoiaHR0cHM6Ly9hcHAubmVwdHVuZS5haSIsImFwaV9rZXkiOiIzMGUyN2Q2ZS05MjVkLTRlMzItODYwZS0yODQ3ZWU3ZTdmMmEifQ==",
    )  # TODO: put token in config file


    params = {"Epochs": EPOCHS, "Batch size": BATCH_SIZE, "Learning rate": LEARNING_RATE, "Remove baseline wander":RMV_BLW, "Notch filter": NOTCH_FILTER, "Lowpass filter": LOW_PASS, "MinMaxScaling": MINMAX_SCALE, "Sampling frequency":FS, "Dataset date": DATASET_DATE, "Task": TASK}
    ntune["parameters"] = params
    loss_params = {"Loss": "categorical_focal","Balanced_batch": False}
    ntune["parameters_loss"] = loss_params
    ntune["Test_data"] = True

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

    y_train = preprocess_labels(y_train, TASK)
    y_test = preprocess_labels(y_test, TASK)
    #y_test = preprocess_labels(y_test, TASK)
    #plot_12_lead_ecg(X_train[ECG_SAMPLE_PLOT,:,:], sampling_rate=FS, description="signal_quality_check")

    #X_train, y_train = exclude_flat_ecgs(X_train, y_train)
    #X_test, y_test = exclude_flat_ecgs(X_test, y_test)


    if (TASK == "task5"):
        y_train = tf.keras.utils.to_categorical(y_train)
        y_test = tf.keras.utils.to_categorical(y_test)
        #y_test = tf.keras.utils.to_categorical(y_test)

    #X_train = X_train[:500]
    #y_train = y_train[:500]

    #X_test = X_test[:500]
    #y_test = y_test[:500]
    print(X_train.shape)
    print(y_train.shape)

    print("Klasser trening :",np.unique(y_train, return_counts=True))
    print("Klasser validering :",np.unique(y_test, return_counts=True))
    #print("Klasser test :",np.unique(y_test, return_counts=True))
    #y_train = np.expand_dims(y_train,1)
    #n_classes = y_train.shape[1]
    n_classes = 4 #np.unique(y_train).shape[-1]
    y_train = np.asarray(y_train)
    y_test = np.asarray(y_test)
    #y_train = np.expand_dims(y_train, 1)
    #y_val = np.expand_dims(y_val, 1)

    print("y_train: ",y_train.shape)

    weight_decay = 1e-5
    early_stop_lr = 1e-5
    device = torch.device('cuda:0')

    saved_dir = './eval/'
    os.makedirs('./eval/', exist_ok=True)

    pth = './12_lead_ECGFounder.pth'
    model = ft_12lead_ECGFounder_categorical(device, pth, n_classes, linear_prob=False)

    ###############################
    # Added balanced batch sampler
    ###############################

    # Convert labels to a simple 1D tensor of integers (if not already)
    labels = torch.tensor(np.argmax(y_train, axis=1) if y_train.ndim > 1 else y_train)

    # Compute class counts
    class_sample_counts = np.bincount(labels)
    print("Class sample counts:", class_sample_counts)

    # Inverse of frequency gives class weights
    class_weights = 1. / class_sample_counts
    sample_weights = class_weights[labels]

    sampler = WeightedRandomSampler(
        weights=sample_weights,
        num_samples=len(sample_weights),
        replacement=True
    )
    ################################

    train_dataset = ECGDataset(X_train, y_train)
    trainloader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        #sampler=sampler,
        shuffle=True, #shuffle is here replaced with sampler
        num_workers=0  # 🔥 Important to avoid fork + JAX issue
    )

    test_dataset = ECGDataset(X_test, y_test)
    testloader = DataLoader(
        test_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0  # 🔥 Important to avoid fork + JAX issue
    )

    #criterion = nn.BCEWithLogitsLoss()
    #criterion = AsymmetricFocalLossMultiLabel(gamma_pos=GAMMA_POSITIVE, gamma_neg=GAMMA_NEGATIVE, alpha=ALPHA)
    #criterion = coral_loss()

    print("###################")
    print("n_classes: ",n_classes)
    print("###################")


    #optimizer = optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    optimizer = AdamMuon(model.parameters(), lr=LEARNING_RATE)
    #criterion = nn.CrossEntropyLoss()
    criterion = MultiClassFocalLoss()
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, patience=1, factor=0.1, mode='max', verbose=True
    )

    step = 0
    best_val_auroc = 0.
    total_steps_per_epoch = len(trainloader)
    eval_steps = total_steps_per_epoch
    current_lr = LEARNING_RATE

    for epoch in range(EPOCHS):
        for batch in tqdm(trainloader, desc='Training'):
            input_x, input_y = tuple(t.to(device) for t in batch)
            input_y = input_y.squeeze(-1)
            optimizer.zero_grad()
            logits = model(input_x)  # shape: (batch, n_classes)
            #assert logits.shape[0] == input_y.shape[0], f"Batch mismatch: {logits.shape[0]} vs {input_y.shape[0]}"
            #assert input_y.ndim == 1, f"Labels must be 1D, got shape {input_y.shape}"

            loss = criterion(logits, input_y)
            loss.backward()
            optimizer.step()
            step += 1

            if step % eval_steps == 0:
                print(f'Epoch {epoch} step {step}')
                model.eval()
                all_labels, all_preds = [], []

                with torch.no_grad():
                    for val_batch in tqdm(testloader, desc="Validation", leave=True):
                        input_x, input_y = tuple(t.to(device) for t in val_batch)
                        input_y = input_y.squeeze(-1).long()
                        logits = model(input_x)
                        probs = torch.softmax(logits, dim=1)  # get probabilities for ROC/PRC
                        all_preds.append(probs.cpu())
                        all_labels.append(input_y.cpu())

                all_preds = torch.cat(all_preds)
                all_labels = torch.cat(all_labels)
                all_labels_bin = label_binarize(all_labels, classes=[0, 1, 2, 3])  # shape: (n_samples, n_classes)

                n_classes = all_labels_bin.shape[1]
                for i in range(n_classes):
                    fpr, tpr, _ = roc_curve(all_labels_bin[:, i], all_preds[:, i])
                    roc_auc = auc(fpr, tpr)
                    precision, recall, _ = precision_recall_curve(all_labels_bin[:, i], all_preds[:, i])
                    prc_auc = auc(recall, precision)
                    print(f"Class {i} ROC AUC: {roc_auc:.3f}, PRC AUC: {prc_auc:.3f}")

                    ntune[f"val_AUROC_epoch_history_class{i}"].append(roc_auc)
                    ntune[f"val_AUPRC_epoch_history_class{i}"].append(prc_auc)

                val_auroc = roc_auc  # use last class AUROC for model selection

                # Save best model
                is_best = val_auroc > best_val_auroc
                if is_best:
                    best_val_auroc = val_auroc
                    print('==> Saving new best model!')
                    save_checkpoint({
                        'epoch': epoch,
                        'step': step,
                        'state_dict': model.state_dict(),
                        'optimizer': optimizer.state_dict(),
                        'scheduler': scheduler.state_dict(),
                        'val_auroc': float(val_auroc),
                    }, saved_dir)

                # Update scheduler and check early stop
                scheduler.step(val_auroc)
                current_lr = optimizer.param_groups[0]['lr']
                if current_lr < early_stop_lr:
                    print("Early stop triggered")
                    exit()

                model.train()  # back to training mode

    best_checkpoint = None
    for f in os.listdir(saved_dir):
        if f.startswith("checkpoint_") and f.endswith(".pth"):
            best_checkpoint = os.path.join(saved_dir, f)
    if best_checkpoint is None:
        raise FileNotFoundError("No checkpoint found in ./eval/")

    print(f"Loading best model weights from {best_checkpoint}")
    checkpoint = torch.load(best_checkpoint, map_location=device)
    #model.load_state_dict(checkpoint["state_dict"])
    #model.to(device)
    #model.eval()
    """
    # Remove CORAL head weights due to class mismatch
    for key in list(state_dict.keys()):
        if "dense" in key or "coral_layers" in key:
            print(f"Skipping {key} due to size mismatch or output change")
            del state_dict[key]

    # Load the rest
    model.load_state_dict(state_dict, strict=False)

    model.to(device)
    """
    model.eval()
    all_labels, all_preds = [], []
    with torch.no_grad():
        for batch in tqdm(testloader, desc="Validation", leave=True):
            input_x, input_y = tuple(t.to(device) for t in batch)
            input_y = input_y.squeeze(-1).long()  # shape: (batch_size,)
            logits = model(input_x)
            prob_pred = torch.softmax(logits, dim=1)
            all_preds.append(prob_pred.cpu())
            all_labels.append(input_y.cpu())

    all_preds = torch.cat(all_preds)           # (n_samples, n_classes)
    all_labels = torch.cat(all_labels)         # (n_samples,)

    # Convert to numpy
    # --- Your data (example) ---
    y_score = all_preds.numpy()                    # (500, 4)
    y_true = all_labels.numpy()

    all_preds_np = all_preds.cpu().numpy()
    pred_df = pd.DataFrame(all_preds_np, columns=[f'prob_class_{i}' for i in range(all_preds_np.shape[1])])
    pred_df['predicted_class'] = np.argmax(all_preds_np, axis=1)

    # attach jobID column (must be aligned to the order you produced all_preds)
    pred_df['jobID'] = jobid_test

    # Merge with original df_test (keeps original rows and order)
    df_test = df_test.merge(pred_df, on='jobID', how='left')

    # Save
    out_csv = './reports/test_results/final_dataset/test_results_categorical_focal_foundation_model.csv'
    df_test.to_csv(out_csv, index=False)
    print(f"Saved merged predictions to {out_csv}")


    y_pred = np.argmax(y_score, axis=1)            # (500,)
    y_pred_onehot = np.eye(n_classes)[y_pred]

    all_classes = [0, 1, 2, 3]
    n_classes = len(all_classes)
    y_true_bin = label_binarize(y_true, classes=all_classes)  # (500, 4)

    for i in range(n_classes):
        # ROC & PRC
        fpr, tpr, _ = roc_curve(y_true_bin[:, i], y_score[:, i])
        roc_auc = auc(fpr, tpr)
        precision, recall, _ = precision_recall_curve(y_true_bin[:, i], y_score[:, i])
        prc_auc = auc(recall, precision)
        print(f"Class {i} ROC AUC: {roc_auc:.3f}, PRC AUC: {prc_auc:.3f}")

        # Confusion Matrix: 1D only
        true_bin = (y_true == i).astype(int)
        pred_bin = (y_pred == i).astype(int)
        print(true_bin[:,i].shape)
        print(y_pred_onehot.shape)
        cf = confusion_matrix(true_bin[:,i], y_pred_onehot[:,i]).ravel()
        print(cf)
        tn, fp, fn, tp = np.asarray(cf)
        print(f"Class {i} - TN:{tn} FP:{fp} FN:{fn} TP:{tp}")

        sensitivity = tp / (tp + fn) if (tp + fn) > 0 else 0
        specificity = tn / (tn + fp) if (tn + fp) > 0 else 0
        precision_metric = tp / (tp + fp) if (tp + fp) > 0 else 0
        print(f"Sensitivity: {sensitivity:.3f}, Specificity: {specificity:.3f}, Precision: {precision_metric:.3f}")

        # Store metrics in ntune
        ntune[f"Final_val_AUROC_class{i}"].append(roc_auc)
        ntune[f"Final_val_AUPRC_class{i}"].append(prc_auc)
        ntune[f"Final_val_Sensitivity_class{i}"].append(sensitivity)
        ntune[f"Final_val_Specificity_class{i}"].append(specificity)
        ntune[f"Final_val_Precision_class{i}"].append(precision_metric)

        # --- Compute STEMI / NSTEMI subgroup metrics for class 3 ---
        # Only valid if 'y_test_info' is available
        try:
            if i == 3:  # Only for class 3 (MI class)
                print("\n=== STEMI / NSTEMI subgroup evaluation (class 3) ===")

                # Extract true labels and predicted probabilities for class 3
                all_gt = all_labels[:, 3]  # Ground truth for class 3
                all_pred_prob = all_preds[:, 3]  # Model's predicted probability for class 3

                # Indices for subgroup selection
                indices_nstemi = y_test_info.index[
                    (y_test_info["Indikasjon"].isin(["NSTEMI", "UAP", "ingen"]))
                ].tolist()

                indices_stemi = y_test_info.index[
                    (y_test_info["Indikasjon"].isin(["STEMI", "ingen"]))
                ].tolist()

                # --- STEMI ---
                if len(indices_stemi) > 0:
                    fpr_stemi, tpr_stemi, _ = roc_curve(all_gt[indices_stemi], all_pred_prob[indices_stemi])
                    roc_auc_stemi = auc(fpr_stemi, tpr_stemi)
                    prc_stemi = average_precision_score(all_gt[indices_stemi], all_pred_prob[indices_stemi])
                    print(f"STEMI ROC-AUC: {roc_auc_stemi:.3f}, PRC-AUC: {prc_stemi:.3f}")
                    ntune["Final_val_ROC_stemi"].append(roc_auc_stemi)
                    ntune["Final_val_PRC_stemi"].append(prc_stemi)

                # --- NSTEMI ---
                if len(indices_nstemi) > 0:
                    fpr_nstemi, tpr_nstemi, _ = roc_curve(all_gt[indices_nstemi], all_pred_prob[indices_nstemi])
                    roc_auc_nstemi = auc(fpr_nstemi, tpr_nstemi)
                    prc_nstemi = average_precision_score(all_gt[indices_nstemi], all_pred_prob[indices_nstemi])
                    print(f"NSTEMI ROC-AUC: {roc_auc_nstemi:.3f}, PRC-AUC: {prc_nstemi:.3f}")
                    ntune["Final_val_ROC_nstemi"].append(roc_auc_nstemi)
                    ntune["Final_val_PRC_nstemi"].append(prc_nstemi)

        except Exception as e:
            warnings.warn(f"Failed to compute STEMI/NSTEMI subgroup metrics: {e}")

    # Log overall confusion matrix for the fold
    log_confusion_matrix(ntune, np.argmax(y_true, axis=1), y_pred, 0, epoch)

    shutil.rmtree(saved_dir)



if __name__ == '__main__':
    run(get_parser().parse_args(sys.argv[1:]))
