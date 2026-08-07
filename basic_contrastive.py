import argparse
import sys
import os
import gc
import shutil
import json
import random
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


class ECGContrastiveDataset(Dataset):
    """Returns two independently augmented views of each ECG plus its binary label."""
    def __init__(self, X, y):
        # permute (N, T, C) → (N, C, T) to match model's expected channel-first format
        self.X = torch.FloatTensor(X.copy()).permute(0, 2, 1)
        self.y = torch.FloatTensor(np.asarray(y)).squeeze()

    def _augment(self, x):
        x = x * (0.85 + 0.3 * torch.rand(1))          # random amplitude scale
        x = x + 0.005 * torch.randn_like(x)            # Gaussian noise
        shift = random.randint(-250, 250)
        x = torch.roll(x, shift, dims=-1)              # temporal shift
        return x

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        x = self.X[idx]
        return self._augment(x), self._augment(x), self.y[idx]


class ProjectionHead(nn.Module):
    """Two-layer MLP that maps encoder features to the contrastive embedding space."""
    def __init__(self, in_dim, hidden_dim=512, out_dim=128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, out_dim),
        )

    def forward(self, x):
        return F.normalize(self.net(x), dim=1)


class SupConLoss(nn.Module):
    """Supervised Contrastive Loss (Khosla et al., NeurIPS 2020)."""
    def __init__(self, temperature=0.07):
        super().__init__()
        self.temperature = temperature

    def forward(self, features, labels):
        """
        features : (2N, D) — two L2-normalised views per sample, stacked
        labels   : (2N,)   — labels replicated to match both views
        """
        device = features.device
        n = features.shape[0]
        mask_self = ~torch.eye(n, dtype=torch.bool, device=device)

        labels = labels.contiguous().view(-1, 1)
        mask_pos = (labels == labels.T) & mask_self          # same-class, non-self

        sim = torch.matmul(features, features.T) / self.temperature
        sim = sim - sim.max(dim=1, keepdim=True).values.detach()  # numerical stability

        exp_sim = torch.exp(sim) * mask_self
        log_prob = sim - torch.log(exp_sim.sum(dim=1, keepdim=True) + 1e-8)

        n_pos = mask_pos.sum(dim=1).clamp(min=1)
        mean_log_prob_pos = (mask_pos * log_prob).sum(dim=1) / n_pos
        return -mean_log_prob_pos.mean()


def run(args):
    print("Free mem: ", psutil.virtual_memory())

    # ── Hyperparameters ───────────────────────────────────────────────────────
    BATCH_SIZE         = 32
    FS                 = 500
    TASK               = "task6"
    RMV_BLW            = False
    NOTCH_FILTER       = False
    LOW_PASS           = False
    MINMAX_SCALE       = False
    DATASET_DATE       = "2026-02-16"
    GAMMA_POSITIVE     = 0.5
    GAMMA_NEGATIVE     = 0.5
    ALPHA              = 0.4

    # Contrastive phase
    CONTRASTIVE_EPOCHS = 2
    LR_CON             = 1e-3
    TEMPERATURE        = 0.07
    PROJ_DIM           = 128

    # Fine-tune phase
    FINETUNE_EPOCHS    = 5
    LR_FT_MAX          = 1e-3
    LR_FT_MIN          = 1e-6
    GRAD_CLIP          = 1.0
    USE_AMP            = True

    device    = torch.device('cuda:0')
    saved_dir = './eval/'
    os.makedirs(saved_dir, exist_ok=True)
    pth = './12_lead_ECGFounder.pth'

    wandb.init(
        project="AIECG-MI",
        config={
            "Task": TASK, "Batch size": BATCH_SIZE, "FS": FS,
            "Contrastive_epochs": CONTRASTIVE_EPOCHS, "Temperature": TEMPERATURE,
            "Proj_dim": PROJ_DIM, "Finetune_epochs": FINETUNE_EPOCHS,
            "LR_contrastive": LR_CON, "LR_ft_max": LR_FT_MAX,
            "Dataset_date": DATASET_DATE,
        }
    )

    # ── Load metadata ─────────────────────────────────────────────────────────
    df_dev   = read_label_file(args.train_labels)
    cv_split = read_cv_file(args.cv_files)
    fold_names = sorted([f for f in cv_split.keys() if f.startswith("Fold_")])
    jobid = np.asarray(df_dev["jobID"])

    fold_metrics = {}

    for fold in fold_names:
        print(f"\n{'='*60}\n=== {fold} ===\n{'='*60}")
        train_name = f"train_ecgs_{fold}"
        train_path = f"./data/processed/{train_name}_{FS}hz.npy"
        _ = load_ecg(args.data_folder, df_dev["jobID"], FS, name=train_name)
        X_dev = np.load(train_path)
        print(f"  Loaded {X_dev.shape}")
        


        if RMV_BLW:    X_dev = remove_baseline_wander(X_dev, fs=FS)
        if NOTCH_FILTER: X_dev = notch_filter(X_dev)
        if LOW_PASS:   X_dev = lowpass_filter(X_dev)
        if MINMAX_SCALE: X_dev = minmax_scale_pr_patient_pr_lead(X_dev)

        n = len(X_dev)
        train_idx = np.array([i for i in cv_split[fold]["Train"] if i < n])
        val_idx   = np.array([i for i in cv_split[fold]["Val"]   if i < n])

        df_train = df_dev.iloc[train_idx]
        df_val   = df_dev.iloc[val_idx]

        X_train, _, df_train = inclusion_exclusion_new(X_dev[train_idx], jobid[train_idx], df_train, TASK)
        X_val,   _, df_val   = inclusion_exclusion_new(X_dev[val_idx],   jobid[val_idx],   df_val,   TASK)
        del X_dev; gc.collect()

        y_val_info = df_val[["checked_bangin", "Indikasjon"]].reset_index()
        y_train = np.expand_dims(np.asarray(preprocess_labels(df_train["label"], TASK)), 1)
        y_val   = np.expand_dims(np.asarray(preprocess_labels(df_val["label"],   TASK)), 1)
        print(f"  Train: {X_train.shape}, pos={y_train.sum()}/{len(y_train)}")
        print(f"  Val:   {X_val.shape},   pos={y_val.sum()}/{len(y_val)}")

        # ── Build model ───────────────────────────────────────────────────────
        model = ft_12lead_ECGFounder(device, pth, 1, linear_prob=True)

        # Discover encoder embedding dimension via a hook on the dense head
        feat_cache = {}
        _hook = model.dense.register_forward_hook(
            lambda m, inp, out: feat_cache.update({'feat': inp[0]})
        )
        with torch.no_grad():
            model(torch.zeros(2, X_train.shape[2], X_train.shape[1]).to(device))
        embed_dim = feat_cache['feat'].shape[1]
        print(f"  Encoder embedding dim: {embed_dim}")

        proj_head  = ProjectionHead(embed_dim, 512, PROJ_DIM).to(device)
        supcon     = SupConLoss(temperature=TEMPERATURE)
        scaler_amp = torch.cuda.amp.GradScaler(enabled=USE_AMP)

        # ═══════════════════════════════════════════════════════════════════════
        # Phase 1 — Supervised Contrastive Pre-training
        # Freeze backbone; train projection head + dense head with SupConLoss
        # ═══════════════════════════════════════════════════════════════════════
        for param in model.parameters():
            param.requires_grad = False
        for param in model.dense.parameters():
            param.requires_grad = True

        con_optimizer = AdamMuon(
            list(model.dense.parameters()) + list(proj_head.parameters()),
            lr=LR_CON, weight_decay=1e-4
        )

        con_dataset = ECGContrastiveDataset(X_train, y_train)
        con_loader  = DataLoader(con_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=0, drop_last=True)

        print(f"\n--- Phase 1: Contrastive pre-training ({CONTRASTIVE_EPOCHS} epochs) ---")
        print_trainable_params(model)

        for epoch in range(CONTRASTIVE_EPOCHS):
            model.train(); proj_head.train()
            epoch_loss = 0.
            for view1, view2, labels in tqdm(con_loader, desc=f'  SupCon epoch {epoch+1}/{CONTRASTIVE_EPOCHS}'):
                view1, view2, labels = view1.to(device), view2.to(device), labels.to(device)
                views = torch.cat([view1, view2], dim=0)       # (2N, C, T)
                lbl2  = torch.cat([labels, labels], dim=0)     # (2N,)

                con_optimizer.zero_grad()
                # Run contrastive phase in float32 — frozen backbone can overflow in FP16
                # and SupConLoss exp(sim/T) is numerically unsafe in FP16
                with torch.no_grad():
                    model(views)                               # populates feat_cache via hook
                feats = feat_cache['feat'].float().detach()    # (2N, embed_dim) in fp32
                z     = proj_head(feats)                       # (2N, PROJ_DIM), L2-normalised
                loss  = supcon(z, lbl2.float())

                loss.backward()
                torch.nn.utils.clip_grad_norm_(
                    list(model.dense.parameters()) + list(proj_head.parameters()), GRAD_CLIP
                )
                con_optimizer.step()
                epoch_loss += loss.item()

            mean_loss = epoch_loss / len(con_loader)
            print(f"  SupCon epoch {epoch+1}: loss={mean_loss:.4f}")
            wandb.log({f"{fold}/contrastive_loss": mean_loss, "epoch": epoch})

        _hook.remove()  # no longer need the embedding hook

        # ═══════════════════════════════════════════════════════════════════════
        # Phase 2 — Binary Classification Fine-tuning
        # All layers unfrozen; cosine LR from LR_FT_MAX → LR_FT_MIN
        # ═══════════════════════════════════════════════════════════════════════
        for param in model.parameters():
            param.requires_grad = True

        criterion   = AsymmetricFocalLossMultiLabel(
            gamma_pos=GAMMA_POSITIVE, gamma_neg=GAMMA_NEGATIVE, alpha=ALPHA
        )
        train_dataset = ECGDataset(X_train, y_train)
        val_dataset   = ECGDataset(X_val,   y_val)
        trainloader   = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True,  num_workers=0)
        valloader     = DataLoader(val_dataset,   batch_size=BATCH_SIZE, shuffle=False, num_workers=0)

        ft_optimizer = AdamMuon(model.parameters(), lr=LR_FT_MAX, weight_decay=1e-4)
        total_ft_steps = FINETUNE_EPOCHS * len(trainloader)
        ft_scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            ft_optimizer, T_max=total_ft_steps, eta_min=LR_FT_MIN
        )

        print(f"\n--- Phase 2: Binary fine-tuning ({FINETUNE_EPOCHS} epochs) ---")
        print_trainable_params(model)

        best_val_auroc = 0.
        best_ckpt_path = None
        ft_step = 0

        for epoch in range(FINETUNE_EPOCHS):
            model.train()
            for batch in tqdm(trainloader, desc=f'  FT epoch {epoch+1}/{FINETUNE_EPOCHS}'):
                input_x, input_y = tuple(t.to(device) for t in batch)
                input_y = input_y.squeeze(-1)
                ft_optimizer.zero_grad()
                with torch.cuda.amp.autocast(enabled=USE_AMP):
                    outputs = model(input_x)
                    loss    = criterion(outputs, input_y)
                scaler_amp.scale(loss).backward()
                scaler_amp.unscale_(ft_optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
                scaler_amp.step(ft_optimizer)
                scaler_amp.update()
                ft_scheduler.step()
                ft_step += 1
                wandb.log({f"{fold}/ft_lr": ft_scheduler.get_last_lr()[0],
                           f"{fold}/ft_loss": loss.item()}, step=ft_step)

            # Eval at end of each fine-tune epoch
            all_gt, all_pred_prob = evaluate_model(model, valloader, device, eval_name="Val")
            _, val_auroc, sens, spec, f1, val_auprc, ppv, thre = binary_eval_with_dynamic_thresh(
                all_gt, all_pred_prob
            )
            val_auroc = float(val_auroc); val_auprc = float(val_auprc)
            sens = float(sens); spec = float(spec); f1 = float(f1)
            ppv = float(ppv); thre = float(thre)
            wandb.log({f"{fold}/val_AUROC": val_auroc, f"{fold}/val_AUPRC": val_auprc,
                       "epoch": CONTRASTIVE_EPOCHS + epoch})
            print(f"  FT epoch {epoch+1}: AUROC={val_auroc:.4f} AUPRC={val_auprc:.4f}")

            if val_auroc > best_val_auroc:
                best_val_auroc = val_auroc
                save_checkpoint({
                    'epoch': epoch, 'step': ft_step,
                    'state_dict': model.state_dict(),
                    'optimizer': ft_optimizer.state_dict(),
                    'val_auroc': float(val_auroc),
                }, saved_dir)
                best_ckpt_path = os.path.join(
                    saved_dir, f'checkpoint_{ft_step}_{float(val_auroc):.4f}.pth'
                )

        # Load best checkpoint and run final evaluation
        if best_ckpt_path and os.path.exists(best_ckpt_path):
            model.load_state_dict(torch.load(best_ckpt_path, map_location=device)["state_dict"])
        model.to(device).eval()

        all_gt, all_pred_prob = evaluate_model(model, valloader, device, eval_name="Val")
        _, val_auroc, sens, spec, f1, val_auprc, ppv, thre = binary_eval_with_dynamic_thresh(
            all_gt, all_pred_prob
        )

        per_fold = {
            "AUROC": float(val_auroc), "AUPRC": float(val_auprc),
            "Sensitivity": float(sens), "Specificity": float(spec),
            "Precision": float(ppv), "F1": float(f1), "threshold": float(thre),
        }
        wandb.log({f"{fold}/{k}": v for k, v in per_fold.items()})
        for k, v in per_fold.items():
            fold_metrics.setdefault(k, []).append(v)

        log_confusion_matrix(all_gt, (all_pred_prob > thre) * 1, fold, CONTRASTIVE_EPOCHS + FINETUNE_EPOCHS)

        indices_stemi  = y_val_info.index[y_val_info["Indikasjon"].isin(["STEMI",  "ingen"])].tolist()
        indices_nstemi = y_val_info.index[y_val_info["Indikasjon"].isin(["NSTEMI", "UAP", "ingen"])].tolist()
        for grp, idx in [("stemi", indices_stemi), ("nstemi", indices_nstemi)]:
            if idx:
                fpr, tpr, _ = roc_curve(all_gt[idx], all_pred_prob[idx])
                roc_g = auc(fpr, tpr)
                prc_g = average_precision_score(all_gt[idx], all_pred_prob[idx])
                wandb.log({f"{fold}/ROC_{grp}": roc_g, f"{fold}/PRC_{grp}": prc_g})
                fold_metrics.setdefault(f"ROC_{grp}", []).append(float(roc_g))
                fold_metrics.setdefault(f"PRC_{grp}", []).append(float(prc_g))

        # Cleanup
        model.to("cpu")
        del model, proj_head, ft_optimizer, con_optimizer, criterion
        del train_dataset, val_dataset, trainloader, valloader, con_dataset, con_loader
        del all_gt, all_pred_prob, X_train, X_val
        torch.cuda.empty_cache(); gc.collect()
        shutil.rmtree(saved_dir, ignore_errors=True)
        os.makedirs(saved_dir, exist_ok=True)

    wandb.log({f"mean/{k}": float(np.mean(v)) for k, v in fold_metrics.items()})
    wandb.log({f"std/{k}":  float(np.std(v))  for k, v in fold_metrics.items()})
    wandb.finish()


if __name__ == '__main__':
    run(get_parser().parse_args(sys.argv[1:]))
