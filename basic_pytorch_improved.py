import argparse
import sys
import os
import gc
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
    add_noise,
    remove_baseline_wander,
    lowpass_filter,
    scale_signals,
    notch_filter,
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

# Faster CUDA kernels for fixed input sizes
torch.backends.cudnn.benchmark = True


def log_confusion_matrix(all_labels, all_preds, fold_idx, epoch=None):
    cm = confusion_matrix(all_labels, all_preds)

    fig, ax = plt.subplots(figsize=(5, 5))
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
    return filename


def get_parser():
    description = 'Train model(s).'
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument('-l', '--train_labels', type=str, required=True)
    parser.add_argument('-t', '--test_labels', type=str, required=True)
    parser.add_argument('-c', '--cv_files', type=str, required=True)
    parser.add_argument('-d', '--data_folder', type=str, required=True)
    return parser


def unfreeze_by_keywords(model, keywords):
    for param in model.dense.parameters():
        param.requires_grad = True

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


def run(args):

    print("Free mem: ", psutil.virtual_memory())
    EPOCHS = 6
    BATCH_SIZE = 32
    LEARNING_RATE = 1e-3
    RMV_BLW = True
    LOW_PASS = True
    STD_SCALE = False
    NOTCH_FILTER = True
    MINMAX_SCALE = False
    FS = 500
    TASK = "task6"
    GAMMA_POSITIVE = 0.5
    GAMMA_NEGATIVE = 0.5
    ALPHA = 0.4
    DATASET_DATE = "2026-04-17"
    device = torch.device('cuda:0')
    saved_dir = './eval/'
    os.makedirs(saved_dir, exist_ok=True)

    # Improvement flags
    USE_AMP = False           # Mixed precision training
    USE_AUGMENTATION = False  # ECG augmentation during training
    GRAD_CLIP = None         # Max gradient norm; set to None to disable
    STAGE_PATIENCE = 3       # Early-stop evals of no improvement per stage

    # ── Load metadata once ────────────────────────────────────────────────────
    df_dev = read_label_file(args.train_labels)
    cv_split = read_cv_file(args.cv_files)
    fold_names = sorted([f for f in cv_split.keys() if f.startswith("Fold_")])
    jobid = np.asarray(df_dev["jobID"])



    #LEARNING_RATE = learning_rate
    #GAMMA_POSITIVE = gamma_pos
    #GAMMA_NEGATIVE = gamma_neg
    #ALPHA = alpha

    params = {
        "Epochs": EPOCHS, "Batch size": BATCH_SIZE, "Learning rate": LEARNING_RATE,
        "Remove baseline wander": RMV_BLW, "Notch filter": NOTCH_FILTER,
        "Lowpass filter": LOW_PASS, "MinMaxScaling": MINMAX_SCALE,
        "Sampling frequency": FS, "Dataset date": DATASET_DATE, "Task": TASK,
        "AMP": USE_AMP, "Augmentation": USE_AUGMENTATION,
        "Grad clip": GRAD_CLIP, "Stage patience": STAGE_PATIENCE,
    }
    loss_params = {
        "Loss": "AsymmetricFocalLossMultiLabel",
        "Gamma_positive": GAMMA_POSITIVE, "Gamma_negative": GAMMA_NEGATIVE, "Alpha": ALPHA,
    }
    wandb.init(
        project="AIECG-MI",
        config={**params, **{f"loss_{k}": v for k, v in loss_params.items()}}
    )

    fold_results = []  # accumulates per-fold final metrics for summary

    for fold in fold_names:
        print(f"\n=== Training on {fold} ===")
        train_name = f"train_ecgs_{fold}"
        train_path = f"./data/processed/{train_name}_{FS}hz.npy"
        _ = load_ecg(args.data_folder, df_dev["jobID"], FS, name=train_name)
        X_dev = np.load(train_path)
        print(f"  Loaded: {X_dev.shape}, free mem: {psutil.virtual_memory().available / 1e9:.1f} GB")

        if RMV_BLW:
            X_dev = remove_baseline_wander(X_dev, fs=FS)
        if LOW_PASS:
            X_dev = lowpass_filter(X_dev)
        if NOTCH_FILTER:
            X_dev = notch_filter(X_dev)
        if STD_SCALE:
            X_dev = scale_pr_patient_pr_lead(X_dev)
        if MINMAX_SCALE:
            X_dev = minmax_scale_pr_patient_pr_lead(X_dev)

        df_train = df_dev.iloc[cv_split[fold]["Train"]]
        df_val   = df_dev.iloc[cv_split[fold]["Val"]]
        jobid_train = jobid[cv_split[fold]["Train"]]
        jobid_val   = jobid[cv_split[fold]["Val"]]

        X_train = X_dev[cv_split[fold]["Train"]]
        X_val   = X_dev[cv_split[fold]["Val"]]
        del X_dev
        gc.collect()

        X_train, jobid_train, df_train = inclusion_exclusion_new(X_train, jobid_train, df_train, TASK)
        X_val,   jobid_val,   df_val   = inclusion_exclusion_new(X_val,   jobid_val,   df_val,   TASK)

        y_val_info = df_val[["checked_bangin", "Indikasjon"]].reset_index()
        y_train = np.asarray(preprocess_labels(df_train["label"], TASK))
        y_val   = np.asarray(preprocess_labels(df_val["label"],   TASK))
        if TASK == "task5":
            y_train = tf.keras.utils.to_categorical(y_train)
            y_val   = tf.keras.utils.to_categorical(y_val)
        y_train = np.expand_dims(y_train, 1)
        y_val   = np.expand_dims(y_val,   1)

        n_classes = y_train.shape[1]

        print("Klasser trening :", np.unique(y_train, return_counts=True))
        print("Klasser validering :", np.unique(y_val, return_counts=True))

        pth = './12_lead_ECGFounder.pth'
        model = ft_12lead_ECGFounder(device, pth, n_classes, linear_prob=True)

        # pin_memory speeds up host→GPU transfers
        train_dataset = ECGDataset(X_train, y_train)
        trainloader = DataLoader(
            train_dataset, batch_size=BATCH_SIZE, shuffle=True,
            num_workers=0, pin_memory=True,
        )
        val_dataset = ECGDataset(X_val, y_val)
        valloader = DataLoader(
            val_dataset, batch_size=BATCH_SIZE, shuffle=False,
            num_workers=0, pin_memory=True,
        )

        criterion = AsymmetricFocalLossMultiLabel(
            gamma_pos=GAMMA_POSITIVE, gamma_neg=GAMMA_NEGATIVE, alpha=ALPHA
        )

        # AMP scaler — no-op when USE_AMP=False
        scaler = torch.cuda.amp.GradScaler(enabled=USE_AMP)

        epochs_schedule = [
            (5, []),                    # Stage 1: head only
            (5, ["conv3", "conv2"]),    # Stage 2: last conv layers
            (5, ["se_fc1", "se_fc2"]),  # Stage 3: SE block
            (5, "all"),                 # Stage 4: full fine-tune
        ]
        lr_schedule = [1e-2, 1e-3, 1e-4, 1e-5]

        best_val_auroc = 0.
        best_ckpt_path = None
        step = 0
        total_steps_per_epoch = len(trainloader)
        eval_steps = total_steps_per_epoch

        for stage, (n_epochs, keywords) in enumerate(epochs_schedule):
            if keywords == "all":
                for param in model.parameters():
                    param.requires_grad = True
            else:
                unfreeze_by_keywords(model, keywords)

            optimizer = AdamMuon(model.parameters(), lr=lr_schedule[stage])
            # Cosine annealing decays LR smoothly within each stage
            cosine_scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                optimizer, T_max=n_epochs * total_steps_per_epoch, eta_min=lr_schedule[stage] / 10
            )
            print(f"\n--- Stage {stage+1}: lr={lr_schedule[stage]} ---")
            print_trainable_params(model)

            stage_best_auroc = 0.
            stage_patience_counter = 0
            stop_stage = False

            for epoch in range(n_epochs):
                if stop_stage:
                    break

                model.train()
                epoch_loss = 0.0
                train_gt_list, train_pred_list = [], []

                for batch in tqdm(trainloader, desc=f'Stage {stage+1} Ep {epoch+1}/{n_epochs}'):
                    input_x, input_y = tuple(t.to(device) for t in batch)
                    input_y = input_y.squeeze(-1)

                    # On-the-fly ECG augmentation
                    if USE_AUGMENTATION:
                        x_np = input_x.cpu().numpy()
                        x_np = random_shift_ecg_numpy(x_np)
                        x_np = add_noise(x_np)
                        input_x = torch.from_numpy(x_np).float().to(device)

                    # Mixed precision forward + loss
                    with torch.cuda.amp.autocast(enabled=USE_AMP):
                        outputs = model(input_x)
                        loss = criterion(outputs, input_y)

                    optimizer.zero_grad(set_to_none=True)
                    scaler.scale(loss).backward()

                    # Gradient clipping before the optimizer step
                    if GRAD_CLIP is not None:
                        scaler.unscale_(optimizer)
                        torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)

                    scaler.step(optimizer)
                    scaler.update()
                    cosine_scheduler.step()
                    step += 1

                    epoch_loss += loss.item()
                    with torch.no_grad():
                        train_pred_list.append(torch.sigmoid(outputs).cpu().numpy())
                    train_gt_list.append(input_y.cpu().numpy())

                # ── End-of-epoch metrics ──────────────────────────────────────
                avg_train_loss = epoch_loss / len(trainloader)
                train_gt_arr   = np.concatenate(train_gt_list)
                train_pred_arr = np.concatenate(train_pred_list)
                has_both_classes = len(np.unique(train_gt_arr)) > 1
                train_auroc = float(roc_auc_score(train_gt_arr, train_pred_arr)) if has_both_classes else float('nan')
                train_auprc = float(average_precision_score(train_gt_arr, train_pred_arr)) if has_both_classes else float('nan')

                all_gt, all_pred_prob = evaluate_model(model, valloader, device, eval_name="Validation")
                res, val_auroc, res_sens, res_spec, res_f1, val_auprc, val_ppv, thre = binary_eval_with_dynamic_thresh(
                    all_gt, all_pred_prob
                )

                print(
                    f"Stage {stage+1} Epoch {epoch+1}/{n_epochs} | "
                    f"Train loss: {avg_train_loss:.4f} | "
                    f"Train AUROC: {train_auroc:.4f} | Train AUPRC: {train_auprc:.4f} | "
                    f"Val AUROC: {float(val_auroc):.4f} | Val AUPRC: {float(val_auprc):.4f}"
                )
                wandb.log({
                    f"{fold}/train_loss":  avg_train_loss,
                    f"{fold}/train_AUROC": train_auroc,
                    f"{fold}/train_AUPRC": train_auprc,
                    f"{fold}/val_AUROC":   val_auroc,
                    f"{fold}/val_AUPRC":   val_auprc,
                    f"{fold}/lr":          cosine_scheduler.get_last_lr()[0],
                    f"{fold}/stage":       stage + 1,
                }, step=step)

                if val_auroc > best_val_auroc:
                    best_val_auroc = val_auroc
                    print('==> Saving a new val best!')
                    best_ckpt_path = save_checkpoint({
                        'epoch': epoch, 'step': step,
                        'state_dict': model.state_dict(),
                        'optimizer': optimizer.state_dict(),
                        'val_auroc': float(val_auroc) if val_auroc is not None else 0.0,
                    }, saved_dir)

                # Per-stage early stopping
                if val_auroc > stage_best_auroc:
                    stage_best_auroc = val_auroc
                    stage_patience_counter = 0
                else:
                    stage_patience_counter += 1
                    if stage_patience_counter >= STAGE_PATIENCE:
                        print(f"  Early stopping stage {stage+1} (no improvement for {STAGE_PATIENCE} evals)")
                        stop_stage = True

                model.train()

        # Reload best checkpoint before final evaluation
        if best_ckpt_path is not None and os.path.exists(best_ckpt_path):
            print(f"  Loading best checkpoint: {best_ckpt_path}")
            ckpt = torch.load(best_ckpt_path, map_location=device)
            model.load_state_dict(ckpt['state_dict'])

        model.to(device)
        model.eval()
        all_gt, all_pred_prob = evaluate_model(model, valloader, device, eval_name="Validation")
        res, val_auroc, res_sens, res_spec, res_f1, val_auprc, val_ppv, thre = binary_eval_with_dynamic_thresh(
            all_gt, all_pred_prob
        )
        os.makedirs("./reports/figures/foundation_model/", exist_ok=True)
        indices_nstemi = y_val_info.index[y_val_info["Indikasjon"].isin(["NSTEMI", "UAP", "ingen"])].tolist()
        indices_stemi  = y_val_info.index[y_val_info["Indikasjon"].isin(["STEMI",  "ingen"])].tolist()

        fpr_s, tpr_s, _ = roc_curve(all_gt[indices_stemi], all_pred_prob[indices_stemi])
        roc_auc_stemi = auc(fpr_s, tpr_s)
        prc_stemi = average_precision_score(all_gt[indices_stemi], all_pred_prob[indices_stemi])

        fpr_n, tpr_n, _ = roc_curve(all_gt[indices_nstemi], all_pred_prob[indices_nstemi])
        roc_auc_nstemi = auc(fpr_n, tpr_n)
        prc_nstemi = average_precision_score(all_gt[indices_nstemi], all_pred_prob[indices_nstemi])

        # Log all final metrics under the fold namespace
        wandb.log({
            f"{fold}/final_AUROC":       val_auroc,
            f"{fold}/final_AUPRC":       val_auprc,
            f"{fold}/final_sensitivity": res_sens,
            f"{fold}/final_specificity": res_spec,
            f"{fold}/final_precision":   val_ppv,
            f"{fold}/final_F1":          res_f1,
            f"{fold}/final_threshold":   thre,
            f"{fold}/final_ROC_stemi":   roc_auc_stemi,
            f"{fold}/final_PRC_stemi":   prc_stemi,
            f"{fold}/final_ROC_nstemi":  roc_auc_nstemi,
            f"{fold}/final_PRC_nstemi":  prc_nstemi,
        })

        log_confusion_matrix(all_gt, (all_pred_prob > thre) * 1, fold, epoch)

        fold_results.append({
            "fold":        fold,
            "AUROC":       val_auroc,
            "AUPRC":       val_auprc,
            "sensitivity": res_sens,
            "specificity": res_spec,
            "precision":   val_ppv,
            "F1":          res_f1,
            "ROC_stemi":   roc_auc_stemi,
            "PRC_stemi":   prc_stemi,
            "ROC_nstemi":  roc_auc_nstemi,
            "PRC_nstemi":  prc_nstemi,
        })

        model.to("cpu")
        del model, optimizer, criterion, scaler, cosine_scheduler
        del train_dataset, val_dataset, trainloader, valloader
        del all_gt, all_pred_prob, X_train, X_val
        torch.cuda.empty_cache()
        gc.collect()
        shutil.rmtree(saved_dir, ignore_errors=True)
        os.makedirs(saved_dir, exist_ok=True)

    # Cross-fold summary: mean ± std logged as scalars + a results table
    if fold_results:
        df_folds = pd.DataFrame(fold_results).set_index("fold")
        summary = {}
        for col in df_folds.columns:
            summary[f"cv_mean/{col}"] = df_folds[col].mean()
            summary[f"cv_std/{col}"]  = df_folds[col].std()
        wandb.log(summary)
        wandb.log({"cv_results_table": wandb.Table(dataframe=df_folds.reset_index())})

    wandb.finish()


if __name__ == '__main__':
    run(get_parser().parse_args(sys.argv[1:]))
