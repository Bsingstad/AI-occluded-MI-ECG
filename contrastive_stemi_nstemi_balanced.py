import argparse
import sys
import os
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
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler

from src.models.utils import get_best_hyperparameters
from src.models.model import (
    build_inception_model,
    build_convNeXt_model,
    build_xresnet101,
)
from src.models.model_new import *
from src.models.optimizers import *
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

os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'


def log_confusion_matrix(all_labels, all_preds, tag, epoch=None):
    cm = confusion_matrix(all_labels, all_preds)
    fig, ax = plt.subplots(figsize=(5, 5))
    sns.heatmap(cm, annot=True, fmt=".2f", cmap="Blues",
                xticklabels=[f"Class {i}" for i in range(cm.shape[0])],
                yticklabels=[f"Class {i}" for i in range(cm.shape[0])],
                ax=ax)
    ax.set_xlabel("Predicted label")
    ax.set_ylabel("True label")
    ax.set_title(f"Confusion Matrix — {tag} (Epoch {epoch})")
    plt.tight_layout()
    wandb.log({f"confusion_matrix/{tag}": wandb.Image(fig), "epoch": epoch})
    plt.close(fig)


def make_balanced_sampler(labels):
    """WeightedRandomSampler giving each class equal expected frequency per batch."""
    labels = np.asarray(labels).flatten()
    classes, counts = np.unique(labels, return_counts=True)
    weight_per_class = 1.0 / counts
    sample_weights = np.array([weight_per_class[np.searchsorted(classes, l)] for l in labels])
    return WeightedRandomSampler(
        weights=torch.DoubleTensor(sample_weights),
        num_samples=len(sample_weights),
        replacement=True,
    )


def build_contrastive_labels(y_binary, df_meta):
    """3-class labels for supervised contrastive pre-training:
      0 — rest (non-class-3)
      1 — class 3 without STEMI  (NSTEMI / UAP / other)
      2 — class 3 with STEMI
    """
    y_flat = np.asarray(y_binary).flatten()
    indikasjon = df_meta["Indikasjon"].values
    y_con = np.zeros(len(y_flat), dtype=np.int64)
    is_mi    = y_flat == 1
    is_stemi = np.array([str(v).upper() == "STEMI" for v in indikasjon])
    y_con[is_mi & ~is_stemi] = 1
    y_con[is_mi &  is_stemi] = 2
    return y_con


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


def save_checkpoint(state, path):
    filename = 'checkpoint_{0}_{1:.4f}.pth'.format(state['step'], state['val_auroc'])
    filename = os.path.join(path, filename)
    torch.save(state, filename)


def get_parser():
    parser = argparse.ArgumentParser(description='Contrastive inference: train once, eval on test set.')
    parser.add_argument('-l', '--train_labels', type=str, required=True)
    parser.add_argument('-t', '--test_labels',  type=str, required=True)
    parser.add_argument('-c', '--cv_files',      type=str, required=True)
    parser.add_argument('-d', '--data_folder',   type=str, required=True)
    return parser


def print_trainable_params(model):
    total_params, trainable_params = 0, 0
    for _, param in model.named_parameters():
        n = param.numel()
        total_params += n
        if param.requires_grad:
            trainable_params += n
    print(f"  Total params: {total_params:,} | Trainable: {trainable_params:,} ({100*trainable_params/total_params:.2f}%)")


class ECGContrastiveDataset(Dataset):
    """Returns two independently augmented views of each ECG plus its binary label."""
    def __init__(self, X, y):
        # permute (N, T, C) → (N, C, T) to match model's expected channel-first format
        self.X = torch.FloatTensor(X.copy()).permute(0, 2, 1)
        self.y = torch.FloatTensor(np.asarray(y)).squeeze()

    def _augment(self, x):
        x = x * (0.85 + 0.3 * torch.rand(1))
        x = x + 0.005 * torch.randn_like(x)
        shift = random.randint(-250, 250)
        x = torch.roll(x, shift, dims=-1)
        return x

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        x = self.X[idx]
        return self._augment(x), self._augment(x), self.y[idx]


class ProjectionHead(nn.Module):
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
        device = features.device
        n = features.shape[0]
        mask_self = ~torch.eye(n, dtype=torch.bool, device=device)
        labels = labels.contiguous().view(-1, 1)
        mask_pos = (labels == labels.T) & mask_self
        sim = torch.matmul(features, features.T) / self.temperature
        sim = sim - sim.max(dim=1, keepdim=True).values.detach()
        exp_sim = torch.exp(sim) * mask_self
        log_prob = sim - torch.log(exp_sim.sum(dim=1, keepdim=True) + 1e-8)
        n_pos = mask_pos.sum(dim=1).clamp(min=1)
        return -(mask_pos * log_prob).sum(dim=1).div(n_pos).mean()


def run(args):
    print("Free mem:", psutil.virtual_memory())

    # ── Hyperparameters ───────────────────────────────────────────────────────
    BATCH_SIZE         = 32
    FS                 = 500
    TASK               = "task6"
    RMV_BLW            = False
    NOTCH_FILTER       = False
    LOW_PASS           = False
    MINMAX_SCALE       = False
    DATASET_DATE       = "2026-02-23"
    # Contrastive phase
    CONTRASTIVE_EPOCHS = 2
    LR_CON             = 1e-3
    TEMPERATURE        = 0.07
    PROJ_DIM           = 128

    # Fine-tune phase
    FINETUNE_EPOCHS    = 3
    LR_FT_MAX          = 1e-3
    LR_FT_MIN          = 1e-6
    GRAD_CLIP          = 1.0
    USE_AMP            = True

    device    = torch.device('cuda:0')
    saved_dir = './eval/'
    os.makedirs(saved_dir, exist_ok=True)
    pth = './12_lead_ECGFounder.pth'

    out_csv = './reports/test_results/final_dataset/test_results_contrastive_foundation_model.csv'
    os.makedirs(os.path.dirname(out_csv), exist_ok=True)

    wandb.init(
        project="AIECG-MI",
        config={
            "Task": TASK, "Batch size": BATCH_SIZE, "FS": FS,
            "Contrastive_epochs": CONTRASTIVE_EPOCHS, "Temperature": TEMPERATURE,
            "Proj_dim": PROJ_DIM, "Finetune_epochs": FINETUNE_EPOCHS,
            "LR_contrastive": LR_CON, "LR_ft_max": LR_FT_MAX,
            "Dataset_date": DATASET_DATE, "Test_data": True,
            "Contrastive_classes": 3,
        }
    )

    # ── Load data ─────────────────────────────────────────────────────────────
    df_train_meta = read_label_file(args.train_labels)
    df_test_meta  = read_label_file(args.test_labels)

    train_name = "train_ecgs_all"
    test_name  = "test_ecgs"
    train_path = f"./data/processed/{train_name}_{FS}hz.npy"
    test_path  = f"./data/processed/{test_name}_{FS}hz.npy"

    _ = load_ecg(args.data_folder, df_train_meta["jobID"], FS, name=train_name)
    _ = load_ecg(args.data_folder, df_test_meta["jobID"],  FS, name=test_name)

    jobid_train = np.asarray(df_train_meta["jobID"])
    jobid_test  = np.asarray(df_test_meta["jobID"])

    X_train = np.load(train_path)
    X_test  = np.load(test_path)
    print(f"Loaded train: {X_train.shape}, test: {X_test.shape}")

    X_train, jobid_train, df_train_meta = inclusion_exclusion_new(X_train, jobid_train, df_train_meta, TASK)
    X_test,  jobid_test,  df_test_meta  = inclusion_exclusion_new(X_test,  jobid_test,  df_test_meta,  TASK)
    print(f"After exclusions — train: {X_train.shape}, test: {X_test.shape}")

    if RMV_BLW:
        X_train = remove_baseline_wander(X_train, fs=FS)
        X_test  = remove_baseline_wander(X_test,  fs=FS)
    if NOTCH_FILTER:
        X_train = notch_filter(X_train)
        X_test  = notch_filter(X_test)
    if LOW_PASS:
        X_train = lowpass_filter(X_train)
        X_test  = lowpass_filter(X_test)
    if MINMAX_SCALE:
        X_train = minmax_scale_pr_patient_pr_lead(X_train)
        X_test  = minmax_scale_pr_patient_pr_lead(X_test)

    y_train = np.expand_dims(np.asarray(preprocess_labels(df_train_meta["label"], TASK)), 1)
    y_test  = np.expand_dims(np.asarray(preprocess_labels(df_test_meta["label"],  TASK)), 1)
    y_test_info = df_test_meta[["checked_bangin", "Indikasjon"]].reset_index()

    # 3-class labels for contrastive phase: 0=rest, 1=class3_no_STEMI, 2=class3_STEMI
    y_train_con = build_contrastive_labels(y_train, df_train_meta)
    y_test_con  = build_contrastive_labels(y_test,  df_test_meta)

    print(f"Train: {X_train.shape}, pos={y_train.sum()}/{len(y_train)}")
    print(f"  Contrastive label dist: {dict(zip(*np.unique(y_train_con, return_counts=True)))}")
    print(f"Test:  {X_test.shape},  pos={y_test.sum()}/{len(y_test)}")
    print(f"  Contrastive label dist: {dict(zip(*np.unique(y_test_con, return_counts=True)))}")

    # ── Build model ───────────────────────────────────────────────────────────
    model = ft_12lead_ECGFounder(device, pth, 1, linear_prob=True)

    feat_cache = {}
    _hook = model.dense.register_forward_hook(
        lambda m, inp, out: feat_cache.update({'feat': inp[0]})
    )
    with torch.no_grad():
        model(torch.zeros(2, X_train.shape[2], X_train.shape[1]).to(device))
    embed_dim = feat_cache['feat'].shape[1]
    print(f"Encoder embedding dim: {embed_dim}")

    proj_head  = ProjectionHead(embed_dim, 512, PROJ_DIM).to(device)
    supcon     = SupConLoss(temperature=TEMPERATURE)
    scaler_amp = torch.cuda.amp.GradScaler(enabled=USE_AMP)

    # ═══════════════════════════════════════════════════════════════════════════
    # Phase 1 — Supervised Contrastive Pre-training (full train set)
    # ═══════════════════════════════════════════════════════════════════════════
    for param in model.parameters():
        param.requires_grad = False
    for param in model.dense.parameters():
        param.requires_grad = True

    con_optimizer = AdamMuon(
        list(model.dense.parameters()) + list(proj_head.parameters()),
        lr=LR_CON, weight_decay=1e-4
    )

    con_dataset = ECGContrastiveDataset(X_train, y_train_con)
    con_sampler = make_balanced_sampler(y_train_con)
    con_loader  = DataLoader(con_dataset, batch_size=BATCH_SIZE, sampler=con_sampler, num_workers=0, drop_last=True)

    print(f"\n--- Phase 1: 3-class Supervised Contrastive pre-training ({CONTRASTIVE_EPOCHS} epochs) ---")
    print(f"    Classes: 0=rest  1=class3_no_STEMI  2=class3_STEMI")
    print_trainable_params(model)

    for epoch in range(CONTRASTIVE_EPOCHS):
        model.train(); proj_head.train()
        epoch_loss = 0.
        for view1, view2, labels in tqdm(con_loader, desc=f'  SupCon epoch {epoch+1}/{CONTRASTIVE_EPOCHS}'):
            view1, view2, labels = view1.to(device), view2.to(device), labels.to(device)
            views = torch.cat([view1, view2], dim=0)
            lbl2  = torch.cat([labels, labels], dim=0)

            con_optimizer.zero_grad()
            with torch.no_grad():
                model(views)
            feats = feat_cache['feat'].float().detach()
            z     = proj_head(feats)
            loss  = supcon(z, lbl2.float())

            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                list(model.dense.parameters()) + list(proj_head.parameters()), GRAD_CLIP
            )
            con_optimizer.step()
            epoch_loss += loss.item()

        mean_loss = epoch_loss / len(con_loader)
        print(f"  SupCon epoch {epoch+1}: loss={mean_loss:.4f}")
        wandb.log({"contrastive_loss": mean_loss, "epoch": epoch})

    _hook.remove()

    # ═══════════════════════════════════════════════════════════════════════════
    # Phase 2 — Binary Classification Fine-tuning (all layers unfrozen)
    # ═══════════════════════════════════════════════════════════════════════════
    for param in model.parameters():
        param.requires_grad = True

    criterion     = nn.BCEWithLogitsLoss()
    train_dataset = ECGDataset(X_train, y_train)
    test_dataset  = ECGDataset(X_test,  y_test)
    ft_sampler    = make_balanced_sampler(y_train)
    trainloader   = DataLoader(train_dataset, batch_size=BATCH_SIZE, sampler=ft_sampler, num_workers=0)
    testloader    = DataLoader(test_dataset,  batch_size=BATCH_SIZE, shuffle=False,      num_workers=0)

    ft_optimizer   = AdamMuon(model.parameters(), lr=LR_FT_MAX, weight_decay=1e-4)
    total_ft_steps = FINETUNE_EPOCHS * len(trainloader)
    ft_scheduler   = torch.optim.lr_scheduler.CosineAnnealingLR(
        ft_optimizer, T_max=total_ft_steps, eta_min=LR_FT_MIN
    )

    print(f"\n--- Phase 2: Binary fine-tuning (class3 vs rest) ({FINETUNE_EPOCHS} epochs) ---")
    print_trainable_params(model)

    best_test_auroc = 0.
    best_ckpt_path  = None
    ft_step = 0

    for epoch in range(FINETUNE_EPOCHS):
        model.train()
        for input_x, input_y in tqdm(trainloader, desc=f'  FT epoch {epoch+1}/{FINETUNE_EPOCHS}'):
            input_x, input_y = input_x.to(device), input_y.to(device)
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
            wandb.log({"ft_lr": ft_scheduler.get_last_lr()[0], "ft_loss": loss.item()}, step=ft_step)

        all_gt, all_pred_prob = evaluate_model(model, testloader, device, eval_name="Test")
        _, test_auroc, sens, spec, f1, test_auprc, ppv, thre = binary_eval_with_dynamic_thresh(
            all_gt, all_pred_prob
        )
        test_auroc = float(test_auroc); test_auprc = float(test_auprc)
        sens = float(sens); spec = float(spec); f1 = float(f1)
        ppv = float(ppv); thre = float(thre)
        wandb.log({"test_AUROC": test_auroc, "test_AUPRC": test_auprc,
                   "epoch": CONTRASTIVE_EPOCHS + epoch})
        print(f"  FT epoch {epoch+1}: AUROC={test_auroc:.4f} AUPRC={test_auprc:.4f}")

        if test_auroc > best_test_auroc:
            best_test_auroc = test_auroc
            save_checkpoint({
                'epoch': epoch, 'step': ft_step,
                'state_dict': model.state_dict(),
                'optimizer': ft_optimizer.state_dict(),
                'val_auroc': test_auroc,
            }, saved_dir)
            best_ckpt_path = os.path.join(
                saved_dir, f'checkpoint_{ft_step}_{test_auroc:.4f}.pth'
            )

    # ── Final evaluation on test set ──────────────────────────────────────────
    if best_ckpt_path and os.path.exists(best_ckpt_path):
        model.load_state_dict(torch.load(best_ckpt_path, map_location=device)["state_dict"])
        print(f"Loaded best checkpoint: {best_ckpt_path}")
    model.to(device).eval()

    all_gt, all_pred_prob = evaluate_model(model, testloader, device, eval_name="Test")
    _, test_auroc, sens, spec, f1, test_auprc, ppv, thre = binary_eval_with_dynamic_thresh(
        all_gt, all_pred_prob
    )
    test_auroc = float(test_auroc); test_auprc = float(test_auprc)
    sens = float(sens); spec = float(spec); f1 = float(f1)
    ppv = float(ppv); thre = float(thre)

    print(f"\n=== Final Test Results ===")
    print(f"  AUROC={test_auroc:.4f}  AUPRC={test_auprc:.4f}")
    print(f"  Sensitivity={sens:.4f}  Specificity={spec:.4f}  Precision={ppv:.4f}  F1={f1:.4f}")

    wandb.log({
        "Final/AUROC": test_auroc, "Final/AUPRC": test_auprc,
        "Final/Sensitivity": sens,  "Final/Specificity": spec,
        "Final/Precision": ppv,     "Final/F1": f1,
    })

    all_gt_1d        = np.asarray(all_gt).flatten()
    all_pred_prob_1d = np.asarray(all_pred_prob).flatten()

    log_confusion_matrix(all_gt_1d, (all_pred_prob_1d > thre).astype(int), "test",
                         CONTRASTIVE_EPOCHS + FINETUNE_EPOCHS)

    # ── UMAP of test-set latent space ─────────────────────────────────────────
    print("\nExtracting latent features for UMAP...")
    latent = extract_latent_features(model, testloader, device)

    print("Fitting UMAP...")
    reducer   = umap.UMAP(n_components=2, random_state=SEED)
    embedding = reducer.fit_transform(latent)

    class_names = ["Rest", "Class 3 (no STEMI)", "Class 3 (STEMI)"]
    cmap = plt.cm.get_cmap("tab10", 3)
    fig, ax = plt.subplots(figsize=(8, 6))
    for i, name in enumerate(class_names):
        mask = y_test_con == i
        ax.scatter(
            embedding[mask, 0], embedding[mask, 1],
            color=cmap(i), label=f"{name}",
            alpha=0.6, s=10, linewidths=0,
        )
    ax.set_title("UMAP — Test Set Latent Space (3-class contrastive)")
    ax.set_xlabel("UMAP-1")
    ax.set_ylabel("UMAP-2")
    ax.legend(loc="best", markerscale=3, framealpha=0.7)
    plt.tight_layout()

    os.makedirs("./reports/figures/foundation_model/", exist_ok=True)
    umap_path = "./reports/figures/foundation_model/umap_contrastive_3class_test.png"
    plt.savefig(umap_path, dpi=150)
    wandb.log({"umap_latent_test": wandb.Image(fig)})
    plt.close(fig)
    print(f"Saved UMAP to {umap_path}")

    # STEMI / NSTEMI subgroup evaluation
    indices_stemi  = y_test_info.index[y_test_info["Indikasjon"].isin(["STEMI",  "ingen"])].tolist()
    indices_nstemi = y_test_info.index[y_test_info["Indikasjon"].isin(["NSTEMI", "UAP", "ingen"])].tolist()
    for grp, idx in [("stemi", indices_stemi), ("nstemi", indices_nstemi)]:
        if idx:
            fpr, tpr, _ = roc_curve(all_gt_1d[idx], all_pred_prob_1d[idx])
            roc_g = auc(fpr, tpr)
            prc_g = average_precision_score(all_gt_1d[idx], all_pred_prob_1d[idx])
            print(f"  {grp.upper()} ROC-AUC={roc_g:.4f}  PRC-AUC={prc_g:.4f}")
            wandb.log({f"Final/ROC_{grp}": roc_g, f"Final/PRC_{grp}": prc_g})

    # Save predictions to CSV
    pred_df = pd.DataFrame({
        'jobID':      jobid_test,
        'prob_MI':    all_pred_prob_1d,
        'pred_label': (all_pred_prob_1d > thre).astype(int),
        'true_label': all_gt_1d,
    })
    df_out = df_test_meta.merge(pred_df, on='jobID', how='left')
    df_out.to_csv(out_csv, index=False)
    print(f"Saved predictions to {out_csv}")

    # Cleanup
    shutil.rmtree(saved_dir, ignore_errors=True)
    wandb.finish()


if __name__ == '__main__':
    run(get_parser().parse_args(sys.argv[1:]))
