import argparse
import sys
import os
import gc
import glob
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
    augment_ecg_batch,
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

# Parse arguments.
def get_parser():
    description = 'Train model(s).'
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument('-l', '--train_labels', type=str, required=True)
    parser.add_argument('-t', '--test_labels', type=str, required=True)
    parser.add_argument('-c', '--cv_files', type=str, required=True)
    parser.add_argument('-d', '--data_folder', type=str, required=True)
    return parser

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


SWEEP_CONFIG = {
    "method": "bayes",
    "metric": {"name": "mean/AUROC", "goal": "maximize"},
    "parameters": {
        "learning_rate": {"values": [0.001, 0.01, 0.1]},
        "alpha":         {"values": [0.4, 0.5, 0.6]},
        "gamma_pos":     {"values": [0.5, 1.0, 2.0]},
        "gamma_neg":     {"values": [0.5, 1.0, 2.0]},
    },
}


# Run the code.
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
    DATASET_DATE = "2026-02-16"
    device = torch.device('cuda:0')
    saved_dir = './eval/'
    os.makedirs(saved_dir, exist_ok=True)

    # ── Load metadata once ────────────────────────────────────────────────────
    df_dev = read_label_file(args.train_labels)
    cv_split = read_cv_file(args.cv_files)
    fold_names = sorted([f for f in cv_split.keys() if f.startswith("Fold_")])
    jobid = np.asarray(df_dev["jobID"])

    # ── Hyperparameter sweep via wandb agent ──────────────────────────────────
    def sweep_run():
        wandb.init()
        cfg = wandb.config

        LEARNING_RATE  = cfg.learning_rate
        GAMMA_POSITIVE = cfg.gamma_pos
        GAMMA_NEGATIVE = cfg.gamma_neg
        ALPHA          = cfg.alpha

        wandb.config.update({
            "Epochs": EPOCHS, "Batch size": BATCH_SIZE,
            "Remove baseline wander": RMV_BLW, "Notch filter": NOTCH_FILTER,
            "Lowpass filter": LOW_PASS, "MinMaxScaling": MINMAX_SCALE,
            "Sampling frequency": FS, "Dataset date": DATASET_DATE, "Task": TASK,
            "Loss": "AsymmetricFocalLossMultiLabel",
        }, allow_val_change=True)

        fold_metrics = {}

        for fold in fold_names:
            print(f"\n=== Training on {fold} ===")
            train_name = f"train_ecgs_{fold}"
            train_path = f"./data/processed/{train_name}_{FS}hz.npy"
            _ = load_ecg(args.data_folder, df_dev["jobID"], FS, name=train_name)
            X_dev = np.load(train_path)
            print(f"  Loaded: {X_dev.shape}, free mem: {psutil.virtual_memory().available / 1e9:.1f} GB")
            #continue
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

            n = len(X_dev)
            train_idx = np.array([i for i in cv_split[fold]["Train"] if i < n])
            val_idx   = np.array([i for i in cv_split[fold]["Val"]   if i < n])

            df_train    = df_dev.iloc[train_idx]
            df_val      = df_dev.iloc[val_idx]
            jobid_train = jobid[train_idx]
            jobid_val   = jobid[val_idx]

            X_train = X_dev[train_idx]
            X_val   = X_dev[val_idx]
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

            n_classes = y_train.shape[1]  # 1 for binary

            print("Klasser trening :", np.unique(y_train, return_counts=True))
            print("Klasser validering :", np.unique(y_val, return_counts=True))

            pth = './12_lead_ECGFounder.pth'
            model = ft_12lead_ECGFounder(device, pth, n_classes, linear_prob=True)

            train_dataset = ECGDataset(X_train, y_train)
            trainloader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True,  num_workers=4, pin_memory=True)
            val_dataset  = ECGDataset(X_val,   y_val)
            valloader    = DataLoader(val_dataset,   batch_size=BATCH_SIZE, shuffle=False, num_workers=4, pin_memory=True)

            criterion = AsymmetricFocalLossMultiLabel(
                gamma_pos=GAMMA_POSITIVE, gamma_neg=GAMMA_NEGATIVE, alpha=ALPHA
            )
            scaler = torch.cuda.amp.GradScaler()

            WARMUP_EPOCHS = 3
            LR_WARMUP    = 1e-2
            LR_MAX       = 1e-3   # cosine start after warmup
            LR_MIN       = 1e-6   # cosine end

            # Unfreeze groups: last backbone stage → first, then stem
            n_backbone_stages = len(model.stage_list)
            unfreeze_groups = [
                [f"stage_list.{i}"]
                for i in range(n_backbone_stages - 1, -1, -1)
            ] + [["first_conv", "first_bn", "first_activation"]]
            total_unfreeze_stages = len(unfreeze_groups)

            best_val_auroc = 0.
            step = 0
            total_steps_per_epoch = len(trainloader)
            eval_steps = total_steps_per_epoch

            def _run_epoch(epoch_desc, epoch_idx):
                nonlocal step, best_val_auroc
                model.train()
                for batch in tqdm(trainloader, desc=epoch_desc):
                    input_x, input_y = tuple(t.to(device) for t in batch)
                    input_y = input_y.squeeze(-1)
                    optimizer.zero_grad()
                    with torch.cuda.amp.autocast():
                        outputs = model(input_x)
                        loss = criterion(outputs, input_y)
                    scaler.scale(loss).backward()
                    scaler.step(optimizer)
                    scaler.update()
                    step += 1

                    if step % eval_steps == 0:
                        print(f'{epoch_desc} step {step}')
                        all_gt, all_pred_prob = evaluate_model(model, valloader, device, eval_name="Validation")
                        res, val_auroc, res_sens, res_spec, res_f1, val_auprc, val_ppv, thre = binary_eval_with_dynamic_thresh(
                            all_gt, all_pred_prob
                        )
                        wandb.log({"val_AUROC_epoch_history": val_auroc, "val_AUPRC_epoch_history": val_auprc}, step=step)

                        if val_auroc > best_val_auroc:
                            best_val_auroc = val_auroc
                            print('==> Saving a new val best!')
                            save_checkpoint({
                                'epoch': epoch_idx, 'step': step,
                                'state_dict': model.state_dict(),
                                'optimizer': optimizer.state_dict(),
                                'val_auroc': float(val_auroc) if val_auroc is not None else 0.0,
                            }, saved_dir)
                        model.train()

            # ── Phase 1: warmup (head only) ───────────────────────────────────
            for param in model.parameters():
                param.requires_grad = False
            for param in model.dense.parameters():
                param.requires_grad = True

            optimizer = AdamMuon(model.parameters(), lr=LR_WARMUP)
            print(f"\n--- Warmup ({WARMUP_EPOCHS} epochs, lr={LR_WARMUP}) ---")
            print_trainable_params(model)

            for epoch in range(WARMUP_EPOCHS):
                _run_epoch(f'Warmup epoch {epoch+1}/{WARMUP_EPOCHS}', epoch)

            # ── Phase 2: gradual unfreeze with cosine LR decay ────────────────
            global_epoch = WARMUP_EPOCHS
            for group_idx, group_keys in enumerate(unfreeze_groups):
                cos_lr = LR_MIN + 0.5 * (LR_MAX - LR_MIN) * (
                    1 + math.cos(math.pi * group_idx / total_unfreeze_stages)
                )
                for name, param in model.named_parameters():
                    if any(k in name for k in group_keys):
                        param.requires_grad = True

                optimizer = AdamMuon(model.parameters(), lr=cos_lr)
                print(f"\n--- Unfreeze stage {group_idx+1}/{total_unfreeze_stages}: {group_keys}, lr={cos_lr:.2e} ---")
                print_trainable_params(model)

                _run_epoch(f'Unfreeze {group_idx+1}/{total_unfreeze_stages}', global_epoch)
                global_epoch += 1

            # Load best saved checkpoint before final evaluation
            ckpt_files = sorted(glob.glob(os.path.join(saved_dir, "checkpoint_*.pth")))
            if ckpt_files:
                best_ckpt = ckpt_files[-1]
                print(f"Loading best checkpoint: {best_ckpt}")
                model.load_state_dict(torch.load(best_ckpt, map_location=device)["state_dict"])

            model.to(device)
            model.eval()
            all_gt, all_pred_prob = evaluate_model(model, valloader, device, eval_name="Validation")
            res, val_auroc, res_sens, res_spec, res_f1, val_auprc, val_ppv, thre = binary_eval_with_dynamic_thresh(
                all_gt, all_pred_prob
            )

            per_fold = {
                "AUROC":        float(val_auroc),
                "AUPRC":        float(val_auprc),
                "Sensitivity":  float(res_sens),
                "Specificity":  float(res_spec),
                "Precision":    float(val_ppv),
                "F1":           float(res_f1),
                "threshold":    float(thre),
            }
            wandb.log({f"{fold}/{k}": v for k, v in per_fold.items()})
            for k, v in per_fold.items():
                fold_metrics.setdefault(k, []).append(v)

            log_confusion_matrix(all_gt, (all_pred_prob > thre) * 1, fold, global_epoch)

            os.makedirs("./reports/figures/foundation_model/", exist_ok=True)
            indices_nstemi = y_val_info.index[y_val_info["Indikasjon"].isin(["NSTEMI", "UAP", "ingen"])].tolist()
            indices_stemi  = y_val_info.index[y_val_info["Indikasjon"].isin(["STEMI",  "ingen"])].tolist()

            fpr_s, tpr_s, _ = roc_curve(all_gt[indices_stemi], all_pred_prob[indices_stemi])
            roc_auc_stemi = auc(fpr_s, tpr_s)
            prc_stemi = average_precision_score(all_gt[indices_stemi], all_pred_prob[indices_stemi])
            wandb.log({f"{fold}/ROC_stemi": roc_auc_stemi, f"{fold}/PRC_stemi": prc_stemi})
            fold_metrics.setdefault("ROC_stemi", []).append(float(roc_auc_stemi))
            fold_metrics.setdefault("PRC_stemi", []).append(float(prc_stemi))

            fpr_n, tpr_n, _ = roc_curve(all_gt[indices_nstemi], all_pred_prob[indices_nstemi])
            roc_auc_nstemi = auc(fpr_n, tpr_n)
            prc_nstemi = average_precision_score(all_gt[indices_nstemi], all_pred_prob[indices_nstemi])
            wandb.log({f"{fold}/ROC_nstemi": roc_auc_nstemi, f"{fold}/PRC_nstemi": prc_nstemi})
            fold_metrics.setdefault("ROC_nstemi", []).append(float(roc_auc_nstemi))
            fold_metrics.setdefault("PRC_nstemi", []).append(float(prc_nstemi))

            model.to("cpu")
            del model, optimizer, criterion, scaler
            del train_dataset, val_dataset, trainloader, valloader
            del all_gt, all_pred_prob, X_train, X_val
            torch.cuda.empty_cache()
            gc.collect()
            shutil.rmtree(saved_dir, ignore_errors=True)
            os.makedirs(saved_dir, exist_ok=True)

        # Log mean ± std across folds for this sweep run
        wandb.log({f"mean/{k}": float(np.mean(v)) for k, v in fold_metrics.items()})
        wandb.log({f"std/{k}":  float(np.std(v))  for k, v in fold_metrics.items()})
        wandb.finish()

    sweep_id = wandb.sweep(SWEEP_CONFIG, project="AIECG-MI")
    wandb.agent(sweep_id, function=sweep_run, count=40)


if __name__ == '__main__':
    run(get_parser().parse_args(sys.argv[1:]))
