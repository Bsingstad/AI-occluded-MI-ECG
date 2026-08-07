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
from einops import rearrange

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


# ──────────────────────────────────────────────────────────────────────────────
# S4D Model
# ──────────────────────────────────────────────────────────────────────────────

class S4DKernel(nn.Module):
    def __init__(self, d_model: int, d_state: int = 64,
                 dt_min: float = 0.001, dt_max: float = 0.1):
        super().__init__()
        self.d_model = d_model
        self.d_state = d_state

        log_dt = torch.rand(d_model) * (math.log(dt_max) - math.log(dt_min)) \
                 + math.log(dt_min)
        self.log_dt = nn.Parameter(log_dt)

        A_re = -0.5 * torch.ones(d_model, d_state)
        A_im = torch.arange(d_state).float().unsqueeze(0).expand(d_model, -1) * math.pi
        self.A_re = nn.Parameter(A_re)
        self.A_im = nn.Parameter(A_im)

        B = torch.randn(d_model, d_state, 2) / math.sqrt(d_state)
        C = torch.randn(d_model, d_state, 2) / math.sqrt(d_state)
        self.B = nn.Parameter(B)
        self.C = nn.Parameter(C)

    def forward(self, L: int) -> torch.Tensor:
        dt = self.log_dt.exp()
        A  = torch.complex(self.A_re, self.A_im)
        dA = torch.exp(dt.unsqueeze(-1) * A)
        B  = torch.view_as_complex(self.B.float())
        C  = torch.view_as_complex(self.C.float())
        k  = torch.arange(L, device=dA.device)
        dA_powers = dA.unsqueeze(-1) ** k.view(1, 1, L)
        dB = dt.unsqueeze(-1) * B
        CB = (C * dB).unsqueeze(-1)
        K  = 2 * (CB * dA_powers).real.sum(dim=1)   # (d_model, L)
        return K


class S4DLayer(nn.Module):
    def __init__(self, d_model: int, d_state: int = 64, dropout: float = 0.0):
        super().__init__()
        self.kernel   = S4DKernel(d_model, d_state)
        self.D        = nn.Parameter(torch.randn(d_model))
        self.out_proj = nn.Linear(d_model, d_model)
        self.norm     = nn.LayerNorm(d_model)
        self.drop     = nn.Dropout(dropout)
        self.act      = nn.GELU()

    def forward(self, u: torch.Tensor) -> torch.Tensor:
        B, L, d = u.shape
        K   = self.kernel(L)                                    # (d, L)
        u_f = torch.fft.rfft(u, n=2 * L, dim=1)               # (B, L+1, d)
        K_f = torch.fft.rfft(K, n=2 * L, dim=-1)              # (d, L+1)
        y   = torch.fft.irfft(u_f * K_f.T.unsqueeze(0), n=2 * L, dim=1)[:, :L]
        y   = y + u * self.D
        y   = self.norm(y + self.drop(self.act(self.out_proj(y))))
        return y


class S4DBlock(nn.Module):
    def __init__(self, d_model: int, d_state: int = 64,
                 mlp_ratio: float = 2.0, dropout: float = 0.1):
        super().__init__()
        self.s4d  = S4DLayer(d_model, d_state, dropout)
        self.norm = nn.LayerNorm(d_model)
        d_ff      = int(d_model * mlp_ratio)
        self.mlp  = nn.Sequential(
            nn.Linear(d_model, d_ff), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(d_ff, d_model), nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.s4d(x)
        x = x + self.mlp(self.norm(x))
        return x


class S4ECGClassifier(nn.Module):
    """
    12-lead ECG classifier using stacked S4D blocks.
    Input: (B, 12, T)  — batch × leads × time samples
    """
    def __init__(self, num_classes: int = 1, d_model: int = 128,
                 d_state: int = 64, num_layers: int = 6, dropout: float = 0.1):
        super().__init__()
        self.num_classes = num_classes
        self.lead_encoder = nn.Sequential(
            nn.Conv1d(1, 32, kernel_size=25, stride=2, padding=12),
            nn.GELU(),
            nn.Conv1d(32, d_model, kernel_size=15, stride=5, padding=7),
            nn.GELU(),
        )
        self.lead_fuse  = nn.Sequential(
            nn.Linear(12 * d_model, d_model),
            nn.LayerNorm(d_model),
        )
        self.s4d_blocks = nn.Sequential(
            *[S4DBlock(d_model, d_state, mlp_ratio=2.0, dropout=dropout)
              for _ in range(num_layers)]
        )
        self.head = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, d_model // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model // 2, num_classes if num_classes > 1 else 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Accept both (B, 12, T) and (B, T, 12); normalise to (B, 12, T)
        if x.shape[1] != 12 and x.shape[2] == 12:
            x = x.permute(0, 2, 1)
        B, n_leads, T = x.shape
        x = rearrange(x, 'b l t -> (b l) 1 t')
        x = self.lead_encoder(x)                # (B·12, d_model, T')
        x = rearrange(x, '(b l) d t -> b t (l d)', b=B, l=n_leads)
        x = self.lead_fuse(x)                   # (B, T', d_model)
        x = self.s4d_blocks(x)                  # (B, T', d_model)
        x = x.mean(dim=1)                       # (B, d_model)
        logits = self.head(x)                   # (B, 1) or (B, num_classes)
        if self.num_classes == 1:
            logits = logits.squeeze(-1)         # (B,)
        return logits


class FocalLoss(nn.Module):
    def __init__(self, alpha: float = 0.75, gamma: float = 2.0):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        bce     = F.binary_cross_entropy_with_logits(logits, targets.float(), reduction='none')
        pt      = torch.exp(-bce)
        alpha_t = self.alpha * targets + (1 - self.alpha) * (1 - targets)
        return (alpha_t * (1 - pt) ** self.gamma * bce).mean()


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


# Run the code.
def run(args):

    print("Free mem: ", psutil.virtual_memory())
    EPOCHS = 20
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

    # ── Hyperparameter sweep ──────────────────────────────────────────────────
    for learning_rate in [0.001, 0.01, 0.1]:
        for alpha in [0.4, 0.5, 0.6]:
            for gamma_pos in [0.5, 1.0, 2.0]:
                for gamma_neg in [0.5, 1.0, 2.0]:

                    LEARNING_RATE = learning_rate
                    GAMMA_POSITIVE = gamma_pos
                    GAMMA_NEGATIVE = gamma_neg
                    ALPHA = alpha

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
                        config={**params, **{f"loss_{k}": v for k, v in loss_params.items()}}
                    )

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
                        # S4D binary: keep labels as 1-D (B,) — no expand_dims
                        y_train = np.asarray(preprocess_labels(df_train["label"], TASK), dtype=np.float32)
                        y_val   = np.asarray(preprocess_labels(df_val["label"],   TASK), dtype=np.float32)

                        print("Klasser trening :", np.unique(y_train, return_counts=True))
                        print("Klasser validering :", np.unique(y_val, return_counts=True))

                        model = S4ECGClassifier(
                            num_classes=1, d_model=128, d_state=64,
                            num_layers=6, dropout=0.1,
                        ).to(device)
                        print(f"S4D params: {sum(p.numel() for p in model.parameters() if p.requires_grad):,}")

                        train_dataset = ECGDataset(X_train, y_train)
                        trainloader   = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True,  num_workers=0)
                        val_dataset   = ECGDataset(X_val,   y_val)
                        valloader     = DataLoader(val_dataset,   batch_size=BATCH_SIZE, shuffle=False, num_workers=0)

                        criterion = FocalLoss(alpha=ALPHA, gamma=GAMMA_POSITIVE)
                        optimizer = AdamMuon(model.parameters(), lr=LEARNING_RATE)

                        best_val_auroc = 0.
                        step = 0

                        for epoch in range(EPOCHS):
                            model.train()
                            train_losses = []
                            for batch in tqdm(trainloader, desc=f'Epoch {epoch+1}/{EPOCHS}'):
                                input_x, input_y = tuple(t.to(device) for t in batch)
                                input_y = input_y.squeeze(-1).float()
                                logits  = model(input_x)
                                loss    = criterion(logits, input_y)
                                optimizer.zero_grad()
                                loss.backward()
                                optimizer.step()
                                step += 1
                                train_losses.append(loss.item())

                            # ── End-of-epoch evaluation ───────────────────
                            train_loss = np.mean(train_losses)
                            model.eval()
                            all_gt, all_pred_prob = [], []
                            with torch.no_grad():
                                for vb in valloader:
                                    vx, vy = tuple(t.to(device) for t in vb)
                                    prob = torch.sigmoid(model(vx))
                                    all_pred_prob.append(prob.cpu().numpy())
                                    all_gt.append(vy.cpu().numpy().squeeze())
                            all_gt        = np.concatenate(all_gt)
                            all_pred_prob = np.concatenate(all_pred_prob)
                            _, val_auroc, res_sens, res_spec, res_f1, val_auprc, val_ppv, thre = binary_eval_with_dynamic_thresh(
                                all_gt, all_pred_prob
                            )

                            print(
                                f"Epoch {epoch+1}/{EPOCHS} | "
                                f"Train loss: {float(train_loss):.4f} | "
                                f"Val AUROC: {float(val_auroc):.4f} | "
                                f"Val AUPRC: {float(val_auprc):.4f} | "
                                f"Sens: {float(res_sens):.3f} | Spec: {float(res_spec):.3f} | "
                                f"Thresh: {float(thre):.3f}"
                            )
                            wandb.log({
                                "train_loss":              float(train_loss),
                                "val_AUROC_epoch_history": float(val_auroc),
                                "val_AUPRC_epoch_history": float(val_auprc),
                                "val_sensitivity":         float(res_sens),
                                "val_specificity":         float(res_spec),
                            }, step=step)

                            if val_auroc > best_val_auroc:
                                best_val_auroc = val_auroc
                                print('==> Saving a new val best!')
                                save_checkpoint({
                                    'epoch': epoch, 'step': step,
                                    'state_dict': model.state_dict(),
                                    'optimizer': optimizer.state_dict(),
                                    'val_auroc': float(val_auroc) if val_auroc is not None else 0.0,
                                }, saved_dir)
                            model.train()

                        model.to(device)
                        model.eval()
                        all_gt, all_pred_prob = [], []
                        with torch.no_grad():
                            for vb in valloader:
                                vx, vy = tuple(t.to(device) for t in vb)
                                prob = torch.sigmoid(model(vx))
                                all_pred_prob.append(prob.cpu().numpy())
                                all_gt.append(vy.cpu().numpy().squeeze())
                        all_gt        = np.concatenate(all_gt)
                        all_pred_prob = np.concatenate(all_pred_prob)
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

                        log_confusion_matrix(all_gt, (all_pred_prob > thre) * 1, fold, epoch)

                        os.makedirs("./reports/figures/foundation_model/", exist_ok=True)
                        indices_nstemi = y_val_info.index[y_val_info["Indikasjon"].isin(["NSTEMI", "UAP", "ingen"])].tolist()
                        indices_stemi  = y_val_info.index[y_val_info["Indikasjon"].isin(["STEMI",  "ingen"])].tolist()

                        fpr_s, tpr_s, _ = roc_curve(all_gt[indices_stemi], all_pred_prob[indices_stemi])
                        roc_auc_stemi = auc(fpr_s, tpr_s)
                        prc_stemi = average_precision_score(all_gt[indices_stemi], all_pred_prob[indices_stemi])
                        wandb.log({"Final_val_ROC_stemi": roc_auc_stemi, "Final_val_PRC_stemi": prc_stemi})

                        fpr_n, tpr_n, _ = roc_curve(all_gt[indices_nstemi], all_pred_prob[indices_nstemi])
                        roc_auc_nstemi = auc(fpr_n, tpr_n)
                        prc_nstemi = average_precision_score(all_gt[indices_nstemi], all_pred_prob[indices_nstemi])
                        wandb.log({"Final_val_ROC_nstemi": roc_auc_nstemi, "Final_val_PRC_nstemi": prc_nstemi})

                        model.to("cpu")
                        del model, optimizer, criterion
                        del train_dataset, val_dataset, trainloader, valloader
                        del all_gt, all_pred_prob, X_train, X_val
                        torch.cuda.empty_cache()
                        gc.collect()
                        shutil.rmtree(saved_dir, ignore_errors=True)
                        os.makedirs(saved_dir, exist_ok=True)

                    wandb.finish()


if __name__ == '__main__':
    run(get_parser().parse_args(sys.argv[1:]))
