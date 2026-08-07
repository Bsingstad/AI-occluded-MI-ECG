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
    precision_recall_curve,
    ConfusionMatrixDisplay,
)
from sklearn.preprocessing import label_binarize

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader

from coral_pytorch.dataset import levels_from_labelbatch

from src.models.utils import get_best_hyperparameters
from src.models.model import (
    build_inception_model,
    build_convNeXt_model,
    build_xresnet101,
)
from src.models.model_new import *
from src.models.optimizers import *
from src.models.losses import (
    AsymmetricFocalLoss,
    CoralFocalLoss,
)
from src.models.foundation_model import (
    ft_12lead_ECGFounder,
    ft_12lead_ECGFounder_ordinal,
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


def coral_probs(logits):
    sig = torch.sigmoid(logits)
    prob = torch.cat([torch.ones_like(sig[:, :1]), sig], dim=1) - \
           torch.cat([sig, torch.zeros_like(sig[:, :1])], dim=1)
    return prob  # (batch, n_classes)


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


def save_checkpoint(state, path):
    filename = 'checkpoint_{0}_{1:.4f}.pth'.format(state['step'], state['val_auroc'])
    filename = os.path.join(path, filename)
    torch.save(state, filename)


def get_parser():
    parser = argparse.ArgumentParser(description='Contrastive + ordinal inference: train once, eval on test set.')
    parser.add_argument('-l', '--train_labels', type=str, required=True)
    parser.add_argument('-t', '--test_labels',  type=str, required=True)
    parser.add_argument('-c', '--cv_files',      type=str, required=True)
    parser.add_argument('-d', '--data_folder',   type=str, required=True)
    parser.add_argument('--skip_pretrain', action='store_true',
                        help='Skip Phase 1 contrastive pre-training and go straight to ordinal fine-tuning.')
    return parser


def unfreeze_by_keywords(model, keywords):
    """Cumulatively unfreeze model.dense plus any layer whose name contains a keyword."""
    for param in model.dense.parameters():
        param.requires_grad = True
    for name, param in model.named_parameters():
        if any(k in name for k in keywords):
            param.requires_grad = True


def print_trainable_params(model):
    total_params, trainable_params = 0, 0
    for _, param in model.named_parameters():
        n = param.numel()
        total_params += n
        if param.requires_grad:
            trainable_params += n
    print(f"  Total params: {total_params:,} | Trainable: {trainable_params:,} ({100*trainable_params/total_params:.2f}%)")


class ECGContrastiveDataset(Dataset):
    """Returns two independently augmented views of each ECG plus its ordinal label."""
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


def eval_ordinal(model, loader, device, n_classes):
    """Run ordinal evaluation; returns (all_labels_bin, all_probs) as numpy arrays."""
    model.eval()
    all_preds, all_labels = [], []
    with torch.no_grad():
        for batch in tqdm(loader, desc="Eval", leave=False):
            input_x, input_y = tuple(t.to(device) for t in batch)
            input_y = input_y.squeeze(-1)
            logits = model(input_x)
            probs  = coral_probs(logits)
            all_preds.append(probs.cpu())
            all_labels.append(input_y.cpu())
    all_preds  = torch.cat(all_preds).numpy()   # (N, n_classes)
    all_labels = torch.cat(all_labels).numpy()  # (N,) ordinal ints
    all_labels_bin = label_binarize(all_labels, classes=list(range(n_classes)))
    return all_labels_bin, all_preds


def run(args):
    print("Free mem:", psutil.virtual_memory())

    # ── Hyperparameters ───────────────────────────────────────────────────────
    BATCH_SIZE    = 32
    FS            = 500
    TASK          = "task4"          # ordinal: 4-class
    N_CLASSES     = 4
    RMV_BLW       = True
    NOTCH_FILTER  = True
    LOW_PASS      = True
    MINMAX_SCALE  = False
    DATASET_DATE  = "2026-04-23"

    # CoralFocalLoss parameters (per-class)
    ALPHA      = [0.30, 0.88, 0.65]
    GAMMA      = [0.23, 1.48, 0.08]
    IMPORTANCE = [0.77, 0.06, 0.92]
    LABEL_SMOOTHING = 0.1

    # Contrastive / fine-tune shared
    TEMPERATURE = 0.07
    PROJ_DIM    = 128
    GRAD_CLIP   = 1.0
    USE_AMP     = True

    # Staged unfreezing schedule (same structure for Phase 1 and Phase 2)
    EPOCHS_SCHEDULE = [
        (1, []),                     # Stage 1: dense / CoralLayer only
        (1, ["conv3", "conv2"]),     # Stage 2: last conv layers
        (1, ["se_fc1", "se_fc2"]),   # Stage 3: SE blocks
        (1, "all"),                  # Stage 4: full fine-tune
    ]
    LR_SCHEDULE1 = [1e-4, 1e-5, 1e-6, 1e-7]
    LR_SCHEDULE2 = [1e-3, 1e-4, 1e-5, 1e-6]

    device    = torch.device('cuda:0')
    saved_dir = './eval/'
    os.makedirs(saved_dir, exist_ok=True)
    pth = './12_lead_ECGFounder.pth'

    out_csv = './reports/test_results/final_dataset/test_results_contrastive_ordinal_foundation_model.csv'
    os.makedirs(os.path.dirname(out_csv), exist_ok=True)

    wandb.init(
        project="AIECG-MI",
        config={
            "Task": TASK, "Batch size": BATCH_SIZE, "FS": FS,
            "Temperature": TEMPERATURE, "Proj_dim": PROJ_DIM,
            "Stages": len(EPOCHS_SCHEDULE), "LR_schedule": LR_SCHEDULE1,
            "Dataset_date": DATASET_DATE, "Test_data": True, "Loss": "CoralFocalLoss",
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

    # Ordinal labels: integer class indices (0–3)
    y_train_raw = np.asarray(preprocess_labels(df_train_meta["label"], TASK))
    y_test_raw  = np.asarray(preprocess_labels(df_test_meta["label"],  TASK))
    y_train = np.expand_dims(y_train_raw, 1)
    y_test  = np.expand_dims(y_test_raw,  1)
    y_test_info = df_test_meta[["checked_bangin", "Indikasjon"]].reset_index()

    print(f"Train: {X_train.shape}, classes={np.unique(y_train_raw, return_counts=True)}")
    print(f"Test:  {X_test.shape},  classes={np.unique(y_test_raw,  return_counts=True)}")

    # ── Build model ───────────────────────────────────────────────────────────
    # Phase 1 uses binary head temporarily just to discover embed_dim via hook;
    # we rebuild with ordinal head before Phase 2.
    model_probe = ft_12lead_ECGFounder(device, pth, 1, linear_prob=True)

    feat_cache = {}
    _hook = model_probe.dense.register_forward_hook(
        lambda m, inp, out: feat_cache.update({'feat': inp[0]})
    )
    with torch.no_grad():
        model_probe(torch.zeros(2, X_train.shape[2], X_train.shape[1]).to(device))
    embed_dim = feat_cache['feat'].shape[1]
    _hook.remove()
    print(f"Encoder embedding dim: {embed_dim}")

    # Use the binary model for Phase 1 contrastive pre-training
    model = model_probe
    _hook = model.dense.register_forward_hook(
        lambda m, inp, out: feat_cache.update({'feat': inp[0]})
    )

    proj_head  = ProjectionHead(embed_dim, 512, PROJ_DIM).to(device)
    supcon     = SupConLoss(temperature=TEMPERATURE)
    scaler_amp = torch.cuda.amp.GradScaler(enabled=USE_AMP)

    global_epoch = 0
    con_step     = 0

    # ═══════════════════════════════════════════════════════════════════════════
    # Phase 1 — Supervised Contrastive Pre-training
    # SupConLoss groups ECGs by ordinal class (0–3) — same class pulled together
    # ═══════════════════════════════════════════════════════════════════════════
    con_dataset      = ECGContrastiveDataset(X_train, y_train)
    con_loader       = DataLoader(con_dataset,      batch_size=BATCH_SIZE, shuffle=True,  num_workers=0, drop_last=True)
    con_test_dataset = ECGContrastiveDataset(X_test, y_test)
    con_test_loader  = DataLoader(con_test_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=0, drop_last=False)

    if args.skip_pretrain:
        print("\n--- Phase 1: Skipped (--skip_pretrain) ---")
    else:
        print(f"\n--- Phase 1: Staged contrastive pre-training ({len(EPOCHS_SCHEDULE)} stages) ---")

    for param in model.parameters():
        param.requires_grad = False

    for stage, (n_epochs, keywords) in enumerate([] if args.skip_pretrain else EPOCHS_SCHEDULE):
        if keywords == "all":
            for param in model.parameters():
                param.requires_grad = True
        else:
            unfreeze_by_keywords(model, keywords)

        trainable_p1  = [p for p in model.parameters() if p.requires_grad] + list(proj_head.parameters())
        con_optimizer = AdamMuon(trainable_p1, lr=LR_SCHEDULE1[stage])
        con_lr_sched  = torch.optim.lr_scheduler.OneCycleLR(
            con_optimizer, max_lr=LR_SCHEDULE1[stage],
            steps_per_epoch=len(con_loader), epochs=n_epochs,
            pct_start=0.1, anneal_strategy='cos', div_factor=10.0, final_div_factor=100.0,
        )

        print(f"\n  Stage {stage+1}: lr={LR_SCHEDULE1[stage]}, keywords={keywords!r}")
        print_trainable_params(model)

        for epoch in range(n_epochs):
            model.train(); proj_head.train()
            epoch_loss = 0.
            for view1, view2, labels in tqdm(con_loader, desc=f'  P1 S{stage+1} E{epoch+1}/{n_epochs}'):
                view1, view2, labels = view1.to(device), view2.to(device), labels.to(device)
                views = torch.cat([view1, view2], dim=0)
                lbl2  = torch.cat([labels, labels], dim=0)

                con_optimizer.zero_grad()
                model(views)
                feats = feat_cache['feat'].float()
                z     = proj_head(feats)
                loss  = supcon(z, lbl2.float())
                loss.backward()
                torch.nn.utils.clip_grad_norm_(trainable_p1, GRAD_CLIP)
                con_optimizer.step()
                con_lr_sched.step()
                con_step += 1
                epoch_loss += loss.item()
                wandb.log({"con_lr": con_lr_sched.get_last_lr()[0], "con_loss": loss.item()}, step=con_step)

            train_loss = epoch_loss / len(con_loader)

            model.eval(); proj_head.eval()
            val_loss = 0.
            with torch.no_grad():
                for view1, view2, labels in con_test_loader:
                    view1, view2, labels = view1.to(device), view2.to(device), labels.to(device)
                    views = torch.cat([view1, view2], dim=0)
                    lbl2  = torch.cat([labels, labels], dim=0)
                    model(views)
                    feats = feat_cache['feat'].float()
                    z     = proj_head(feats)
                    val_loss += supcon(z, lbl2.float()).item()
            val_loss /= len(con_test_loader)

            print(f"  P1 S{stage+1} epoch {epoch+1}: train_loss={train_loss:.4f}  val_loss={val_loss:.4f}")
            wandb.log({"contrastive_train_loss": train_loss, "contrastive_val_loss": val_loss, "epoch": global_epoch})
            global_epoch += 1

    _hook.remove()

    # Transfer backbone weights to ordinal model
    backbone_state = {k: v for k, v in model.state_dict().items() if not k.startswith('dense')}
    model_ord = ft_12lead_ECGFounder_ordinal(device, pth, N_CLASSES, linear_prob=True)
    missing, unexpected = model_ord.load_state_dict(backbone_state, strict=False)
    print(f"Transferred backbone — missing: {len(missing)}, unexpected: {len(unexpected)}")
    model = model_ord
    del model_probe

    # ═══════════════════════════════════════════════════════════════════════════
    # Phase 2 — Ordinal (CORAL) Fine-tuning
    # ═══════════════════════════════════════════════════════════════════════════
    for param in model.parameters():
        param.requires_grad = False

    criterion   = CoralFocalLoss(
        gamma=GAMMA, alpha=ALPHA,
        importance_weights=torch.tensor(IMPORTANCE),
        label_smoothing=LABEL_SMOOTHING,
    )
    train_dataset = ECGDataset(X_train, y_train)
    test_dataset  = ECGDataset(X_test,  y_test)
    trainloader   = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True,  num_workers=0)
    testloader    = DataLoader(test_dataset,  batch_size=BATCH_SIZE, shuffle=False, num_workers=0)

    print(f"\n--- Phase 2: Staged ordinal fine-tuning ({len(EPOCHS_SCHEDULE)} stages) ---")

    best_macro_auroc = 0.
    best_ckpt_path   = None
    ft_step = 0

    for stage, (n_epochs, keywords) in enumerate(EPOCHS_SCHEDULE):
        if keywords == "all":
            for param in model.parameters():
                param.requires_grad = True
        else:
            unfreeze_by_keywords(model, keywords)

        if stage > 0 and best_ckpt_path is not None:
            model.load_state_dict(torch.load(best_ckpt_path, map_location=device)["state_dict"])
            model.to(device)

        ft_optimizer = AdamMuon(
            [p for p in model.parameters() if p.requires_grad],
            lr=LR_SCHEDULE2[stage]
        )
        ft_scheduler = torch.optim.lr_scheduler.OneCycleLR(
            ft_optimizer, max_lr=LR_SCHEDULE2[stage],
            steps_per_epoch=len(trainloader), epochs=n_epochs,
            pct_start=0.1, anneal_strategy='cos', div_factor=10.0, final_div_factor=100.0,
        )

        print(f"\n  Stage {stage+1}: lr={LR_SCHEDULE2[stage]}, keywords={keywords!r}")
        print_trainable_params(model)

        for epoch in range(n_epochs):
            model.train()
            epoch_train_loss = 0.
            for batch in tqdm(trainloader, desc=f'  P2 S{stage+1} E{epoch+1}/{n_epochs}'):
                input_x, input_y = tuple(t.to(device) for t in batch)
                input_y = input_y.squeeze(-1).int()
                ft_optimizer.zero_grad()
                with torch.cuda.amp.autocast(enabled=USE_AMP):
                    logits = model(input_x)
                    levels = levels_from_labelbatch(input_y, N_CLASSES).to(logits.device)
                    loss   = criterion(logits, levels)
                scaler_amp.scale(loss).backward()
                scaler_amp.unscale_(ft_optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
                scaler_amp.step(ft_optimizer)
                scaler_amp.update()
                ft_scheduler.step()
                ft_step += 1
                epoch_train_loss += loss.item()
                wandb.log({"ft_lr": ft_scheduler.get_last_lr()[0], "ft_loss": loss.item()}, step=ft_step)
            epoch_train_loss /= len(trainloader)

            model.eval()
            epoch_val_loss = 0.
            with torch.no_grad():
                for batch in testloader:
                    input_x, input_y = tuple(t.to(device) for t in batch)
                    input_y = input_y.squeeze(-1).int()
                    with torch.cuda.amp.autocast(enabled=USE_AMP):
                        logits = model(input_x)
                        levels = levels_from_labelbatch(input_y, N_CLASSES).to(logits.device)
                        epoch_val_loss += criterion(logits, levels).item()
            epoch_val_loss /= len(testloader)

            all_labels_bin, all_probs = eval_ordinal(model, testloader, device, N_CLASSES)
            aurocs, auprcs = [], []
            for i in range(N_CLASSES):
                roc_i = roc_auc_score(all_labels_bin[:, i], all_probs[:, i])
                prc_i = average_precision_score(all_labels_bin[:, i], all_probs[:, i])
                aurocs.append(roc_i); auprcs.append(prc_i)
                wandb.log({f"test_AUROC_class{i}": roc_i, f"test_AUPRC_class{i}": prc_i, "epoch": global_epoch})
            macro_auroc = float(np.mean(aurocs))
            print(f"  P2 S{stage+1} epoch {epoch+1}: train_loss={epoch_train_loss:.4f}  val_loss={epoch_val_loss:.4f}  "
                  f"macro-AUROC={macro_auroc:.4f}  " + "  ".join(f"C{i}={v:.3f}" for i, v in enumerate(aurocs)))
            wandb.log({"ft_train_loss": epoch_train_loss, "ft_val_loss": epoch_val_loss, "epoch": global_epoch})
            global_epoch += 1

            if macro_auroc > best_macro_auroc:
                best_macro_auroc = macro_auroc
                save_checkpoint({
                    'epoch': epoch, 'step': ft_step,
                    'state_dict': model.state_dict(),
                    'optimizer': ft_optimizer.state_dict(),
                    'val_auroc': macro_auroc,
                }, saved_dir)
                best_ckpt_path = os.path.join(
                    saved_dir, f'checkpoint_{ft_step}_{macro_auroc:.4f}.pth'
                )

    # ── Final evaluation on test set ──────────────────────────────────────────
    if best_ckpt_path and os.path.exists(best_ckpt_path):
        model.load_state_dict(torch.load(best_ckpt_path, map_location=device)["state_dict"])
        print(f"Loaded best checkpoint: {best_ckpt_path}")
    model.to(device).eval()

    all_labels_bin, all_probs = eval_ordinal(model, testloader, device, N_CLASSES)
    y_pred_class = np.argmax(all_probs, axis=1)
    y_true_class = np.argmax(all_labels_bin, axis=1)

    print(f"\n=== Final Test Results ===")
    for i in range(N_CLASSES):
        roc_i = roc_auc_score(all_labels_bin[:, i], all_probs[:, i])
        prc_i = average_precision_score(all_labels_bin[:, i], all_probs[:, i])
        y_true_bin_i = (y_true_class == i)
        y_pred_bin_i = (y_pred_class == i)
        tn, fp, fn, tp = confusion_matrix(y_true_bin_i, y_pred_bin_i).ravel()
        sens_i = tp / (tp + fn) if (tp + fn) > 0 else 0.
        spec_i = tn / (tn + fp) if (tn + fp) > 0 else 0.
        prec_i = tp / (tp + fp) if (tp + fp) > 0 else 0.
        print(f"  Class {i}: AUROC={roc_i:.4f} AUPRC={prc_i:.4f} "
              f"Sens={sens_i:.4f} Spec={spec_i:.4f} Prec={prec_i:.4f}")
        wandb.log({
            f"Final/AUROC_class{i}": roc_i, f"Final/AUPRC_class{i}": prc_i,
            f"Final/Sensitivity_class{i}": sens_i, f"Final/Specificity_class{i}": spec_i,
            f"Final/Precision_class{i}": prec_i,
        })

        # STEMI/NSTEMI subgroup for class 3 (MI)
        if i == 3:
            indices_stemi  = y_test_info.index[y_test_info["Indikasjon"].isin(["STEMI",  "ingen"])].tolist()
            indices_nstemi = y_test_info.index[y_test_info["Indikasjon"].isin(["NSTEMI", "UAP", "ingen"])].tolist()
            for grp, idx in [("stemi", indices_stemi), ("nstemi", indices_nstemi)]:
                if idx:
                    roc_g = roc_auc_score(all_labels_bin[idx, i], all_probs[idx, i])
                    prc_g = average_precision_score(all_labels_bin[idx, i], all_probs[idx, i])
                    print(f"    {grp.upper()} ROC-AUC={roc_g:.4f}  PRC-AUC={prc_g:.4f}")
                    wandb.log({f"Final/ROC_{grp}": roc_g, f"Final/PRC_{grp}": prc_g})

    log_confusion_matrix(y_true_class, y_pred_class, "test", global_epoch)

    # ── UMAP of test-set latent space ─────────────────────────────────────────
    print("\nExtracting latent features for UMAP...")
    latent = extract_latent_features(model, testloader, device)

    print("Fitting UMAP...")
    reducer   = umap.UMAP(n_components=2, random_state=SEED)
    embedding = reducer.fit_transform(latent)

    stemi_mask = y_test_info["Indikasjon"].values == "STEMI"

    class_names = ["No MI", "Possible MI", "Probable MI"]
    cmap = plt.cm.get_cmap("tab10", 6)
    fig, ax = plt.subplots(figsize=(8, 6))

    for i in range(N_CLASSES - 1):  # classes 0, 1, 2
        mask = y_true_class == i
        ax.scatter(
            embedding[mask, 0], embedding[mask, 1],
            color=cmap(i), label=f"Class {i} — {class_names[i]}",
            alpha=0.6, s=10, linewidths=0,
        )

    # Class 3: split by STEMI vs non-STEMI
    mask_class3      = y_true_class == 3
    mask_c3_nonstemi = mask_class3 & ~stemi_mask
    mask_c3_stemi    = mask_class3 &  stemi_mask
    ax.scatter(
        embedding[mask_c3_nonstemi, 0], embedding[mask_c3_nonstemi, 1],
        color=cmap(3), label="Class 3 — MI (non-STEMI)",
        alpha=0.6, s=10, linewidths=0,
    )
    ax.scatter(
        embedding[mask_c3_stemi, 0], embedding[mask_c3_stemi, 1],
        color=cmap(4), label="Class 3 — MI (STEMI)",
        alpha=0.85, s=18, marker='*', linewidths=0,
    )

    ax.set_title("UMAP — Test Set Latent Space (Ordinal Classes)")
    ax.set_xlabel("UMAP-1")
    ax.set_ylabel("UMAP-2")
    ax.legend(loc="best", markerscale=3, framealpha=0.7)
    plt.tight_layout()

    os.makedirs("./reports/figures/foundation_model/", exist_ok=True)
    umap_path = "./reports/figures/foundation_model/umap_contrastive_ordinal_test.png"
    plt.savefig(umap_path, dpi=150)
    wandb.log({"umap_latent_test": wandb.Image(fig)})
    plt.close(fig)
    print(f"Saved UMAP to {umap_path}")

    # Save predictions to CSV
    pred_df = pd.DataFrame(
        all_probs, columns=[f'prob_class_{i}' for i in range(N_CLASSES)]
    )
    pred_df['predicted_class'] = y_pred_class
    pred_df['true_class']      = y_true_class
    pred_df['jobID']           = jobid_test
    df_out = df_test_meta.merge(pred_df, on='jobID', how='left')
    df_out.to_csv(out_csv, index=False)
    print(f"Saved predictions to {out_csv}")

    # Cleanup
    shutil.rmtree(saved_dir, ignore_errors=True)
    wandb.finish()


if __name__ == '__main__':
    run(get_parser().parse_args(sys.argv[1:]))
