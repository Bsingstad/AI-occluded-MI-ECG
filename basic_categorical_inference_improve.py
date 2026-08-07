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

from coral_pytorch.losses import coral_loss
from coral_pytorch.dataset import proba_to_label, label_to_levels, levels_from_labelbatch

import wandb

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

def coral_probs(logits):
    # logits: shape [batch_size, K-1]
    sig = torch.sigmoid(logits)
    # prepend 1 and append 0 for difference calculation
    prob = torch.cat([torch.ones_like(sig[:, :1]), sig], dim=1) - \
           torch.cat([sig, torch.zeros_like(sig[:, :1])], dim=1)
    return prob  # shape [batch_size, K]

os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'  # Suppress TF warnings

def unfreeze_by_keywords(model, keywords):
    try:
        for param in model.dense.parameters():
            param.requires_grad = True
    except AttributeError:
        pass
    for name, param in model.named_parameters():
        if any(k in name for k in keywords):
            param.requires_grad = True

def print_trainable_params(model):
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"\nTotal parameters: {total_params:,}")
    print(f"Trainable parameters: {trainable_params:,} ({100*trainable_params/total_params:.2f}%)")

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
    RMV_BLW = True
    STD_SCALE = False
    NOTCH_FILTER = True
    MINMAX_SCALE = True
    LOW_PASS = True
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



    params = {
        "Epochs": EPOCHS, "Batch size": BATCH_SIZE, "Learning rate": LEARNING_RATE,
        "Remove baseline wander": RMV_BLW, "Notch filter": NOTCH_FILTER,
        "Lowpass filter": LOW_PASS, "MinMaxScaling": MINMAX_SCALE,
        "Sampling frequency": FS, "Dataset date": DATASET_DATE, "Task": TASK,
    }
    loss_params = {"Loss": "categorical_focal", "Balanced_batch": True}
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

    GRAD_CLIP = 1.0
    USE_AMP = True

    device = torch.device('cuda:0')

    saved_dir = './eval/'
    os.makedirs('./eval/', exist_ok=True)

    pth = './12_lead_ECGFounder.pth'
    model = ft_12lead_ECGFounder_categorical(device, pth, n_classes, linear_prob=True)

    # WeightedRandomSampler to address class imbalance
    n_train = X_train.shape[0]
    labels_1d = (np.argmax(y_train, axis=1) if y_train.ndim > 1 else y_train)[:n_train]
    class_sample_counts = np.bincount(labels_1d)
    print("Class sample counts:", class_sample_counts)
    sample_weights = (1. / class_sample_counts)[labels_1d]
    sampler = WeightedRandomSampler(
        weights=sample_weights, num_samples=n_train, replacement=True
    )

    train_dataset = ECGDataset(X_train, y_train)
    trainloader = DataLoader(
        train_dataset, batch_size=BATCH_SIZE, sampler=sampler, num_workers=0
    )

    test_dataset = ECGDataset(X_test, y_test)
    testloader = DataLoader(
        test_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=0
    )

    print(f"n_classes: {n_classes}")

    criterion = MultiClassFocalLoss()

    # Freeze all params; each stage unfreezes one more layer output→input (cumulative)
    for param in model.parameters():
        param.requires_grad = False

    layer_names = list(dict.fromkeys(
        n.split('.')[0] for n, _ in model.named_modules() if n
    ))
    layer_names = list(reversed(layer_names))  # output→input

    total_steps_per_epoch = len(trainloader)
    total_train_steps = len(layer_names) * total_steps_per_epoch

    LR_MAX = 1e-2
    LR_MIN = 1e-6
    WEIGHT_DECAY = 1e-4
    GLOBAL_PATIENCE = 3

    def cosine_lr_at(step):
        return LR_MIN + 0.5 * (LR_MAX - LR_MIN) * (1 + math.cos(math.pi * step / total_train_steps))

    scaler = torch.cuda.amp.GradScaler(enabled=USE_AMP)
    best_val_auroc = 0.
    best_ckpt_path = None
    global_step = 0
    no_improve_stages = 0

    for stage, layer_name in enumerate(layer_names):
        # Unfreeze this layer (cumulative — previously unfrozen layers stay unfrozen)
        for name, param in model.named_parameters():
            if name.split('.')[0] == layer_name:
                param.requires_grad = True

        if stage > 0 and best_ckpt_path is not None:
            chk = torch.load(best_ckpt_path, map_location=device)
            model.load_state_dict(chk["state_dict"])
            model.to(device)
            unfrozen_so_far = set(layer_names[:stage + 1])
            for name, param in model.named_parameters():
                param.requires_grad = name.split('.')[0] in unfrozen_so_far

        trainable_params = [p for p in model.parameters() if p.requires_grad]
        optimizer = AdamMuon(trainable_params, lr=cosine_lr_at(global_step), weight_decay=WEIGHT_DECAY)

        print(f"\n--- Stage {stage+1}/{len(layer_names)}: +'{layer_name}' unfrozen, lr={cosine_lr_at(global_step):.2e} ---")
        print_trainable_params(model)

        # 1 epoch per stage
        model.train()
        for batch in tqdm(trainloader, desc=f'Stage {stage+1}'):
            current_lr = cosine_lr_at(global_step)
            for pg in optimizer.param_groups:
                pg['lr'] = current_lr

            input_x, input_y = tuple(t.to(device) for t in batch)
            input_y = input_y.squeeze(-1)
            optimizer.zero_grad()
            with torch.cuda.amp.autocast(enabled=USE_AMP):
                logits = model(input_x)
                loss = criterion(logits, input_y)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(trainable_params, GRAD_CLIP)
            scaler.step(optimizer)
            scaler.update()
            global_step += 1
            wandb.log({"lr": current_lr, "stage": stage + 1}, step=global_step)

        # Eval at end of each stage
        model.eval()
        all_probs_list, all_labels_list = [], []
        with torch.no_grad():
            for val_batch in tqdm(testloader, desc="Validation", leave=False):
                vx, vy = tuple(t.to(device) for t in val_batch)
                vy = vy.squeeze(-1)
                with torch.cuda.amp.autocast(enabled=USE_AMP):
                    logits_val = model(vx)
                probs = torch.softmax(logits_val, dim=1)
                all_probs_list.append(probs.cpu())
                all_labels_list.append(vy.cpu())

        all_probs_v = torch.cat(all_probs_list).numpy()
        all_labels_v = torch.cat(all_labels_list).numpy()

        for i in range(n_classes):
            fpr, tpr, _ = roc_curve(all_labels_v[:, i], all_probs_v[:, i])
            roc_auc_i = auc(fpr, tpr)
            prc_auc_i = average_precision_score(all_labels_v[:, i], all_probs_v[:, i])
            print(f"  Class {i} ROC-AUC: {roc_auc_i:.3f}, PRC-AUC: {prc_auc_i:.3f}")
            wandb.log({f"val_AUROC_class{i}": roc_auc_i, f"val_AUPRC_class{i}": prc_auc_i}, step=global_step)

        val_auroc = roc_auc_score(all_labels_v, all_probs_v, average='macro')
        wandb.log({"val_AUROC_macro": val_auroc, "stage": stage + 1}, step=global_step)
        print(f"  Macro AUROC: {val_auroc:.4f}")

        is_best = val_auroc > best_val_auroc
        if is_best:
            best_val_auroc = val_auroc
            no_improve_stages = 0
            print('==> Saving new best model!')
            save_checkpoint({
                'stage': stage,
                'step': global_step,
                'state_dict': model.state_dict(),
                'optimizer': optimizer.state_dict(),
                'val_auroc': float(val_auroc),
            }, saved_dir)
            best_ckpt_path = os.path.join(
                saved_dir,
                'checkpoint_{0}_{1:.4f}.pth'.format(global_step, float(val_auroc))
            )
        else:
            no_improve_stages += 1
            if no_improve_stages >= GLOBAL_PATIENCE:
                print(f"Early stop: no improvement for {GLOBAL_PATIENCE} consecutive stages")
                break

    best_checkpoint = None
    for f in os.listdir(saved_dir):
        if f.startswith("checkpoint_") and f.endswith(".pth"):
            best_checkpoint = os.path.join(saved_dir, f)
    if best_checkpoint is None:
        raise FileNotFoundError("No checkpoint found in ./eval/")

    print(f"Loading best model weights from {best_checkpoint}")
    checkpoint = torch.load(best_checkpoint, map_location=device)
    model.load_state_dict(checkpoint["state_dict"])
    model.to(device)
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


    y_pred = np.argmax(y_score, axis=1)
    y_true_1d = np.argmax(y_true, axis=1) if y_true.ndim > 1 else y_true
    y_true_bin = y_true if y_true.ndim > 1 else np.eye(n_classes)[y_true_1d]

    all_classes = [0, 1, 2, 3]
    n_classes = len(all_classes)

    for i in range(n_classes):
        # ROC & PRC
        fpr, tpr, _ = roc_curve(y_true_bin[:, i], y_score[:, i])
        roc_auc = auc(fpr, tpr)
        precision, recall, _ = precision_recall_curve(y_true_bin[:, i], y_score[:, i])
        prc_auc = auc(recall, precision)
        print(f"Class {i} ROC AUC: {roc_auc:.3f}, PRC AUC: {prc_auc:.3f}")

        # Per-class binary confusion matrix
        true_bin_i = (y_true_1d == i).astype(int)
        pred_bin_i = (y_pred == i).astype(int)
        cf = confusion_matrix(true_bin_i, pred_bin_i).ravel()
        tn, fp, fn, tp = np.asarray(cf)
        print(f"Class {i} - TN:{tn} FP:{fp} FN:{fn} TP:{tp}")

        sensitivity = tp / (tp + fn) if (tp + fn) > 0 else 0
        specificity = tn / (tn + fp) if (tn + fp) > 0 else 0
        precision_metric = tp / (tp + fp) if (tp + fp) > 0 else 0
        print(f"Sensitivity: {sensitivity:.3f}, Specificity: {specificity:.3f}, Precision: {precision_metric:.3f}")

        wandb.log({
            f"Final_val_AUROC_class{i}": roc_auc,
            f"Final_val_AUPRC_class{i}": prc_auc,
            f"Final_val_Sensitivity_class{i}": sensitivity,
            f"Final_val_Specificity_class{i}": specificity,
            f"Final_val_Precision_class{i}": precision_metric,
        })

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
                    wandb.log({"Final_val_ROC_stemi": roc_auc_stemi, "Final_val_PRC_stemi": prc_stemi})

                # --- NSTEMI ---
                if len(indices_nstemi) > 0:
                    fpr_nstemi, tpr_nstemi, _ = roc_curve(all_gt[indices_nstemi], all_pred_prob[indices_nstemi])
                    roc_auc_nstemi = auc(fpr_nstemi, tpr_nstemi)
                    prc_nstemi = average_precision_score(all_gt[indices_nstemi], all_pred_prob[indices_nstemi])
                    print(f"NSTEMI ROC-AUC: {roc_auc_nstemi:.3f}, PRC-AUC: {prc_nstemi:.3f}")
                    wandb.log({"Final_val_ROC_nstemi": roc_auc_nstemi, "Final_val_PRC_nstemi": prc_nstemi})

        except Exception as e:
            warnings.warn(f"Failed to compute STEMI/NSTEMI subgroup metrics: {e}")

    log_confusion_matrix(y_true_1d, y_pred, 0, stage)

    wandb.finish()
    shutil.rmtree(saved_dir)



if __name__ == '__main__':
    run(get_parser().parse_args(sys.argv[1:]))
