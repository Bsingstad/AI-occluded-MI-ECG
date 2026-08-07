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

from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    confusion_matrix,
    roc_curve,
    auc,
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
)
from src.models.foundation_model import (
    ft_12lead_ECGFounder,
    binary_eval_with_dynamic_thresh,
    evaluate_model,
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
    safe_lowpass_filter,
)
from src.data.labels.metrics import compute_metrics
from src.visualization.visualize import (
    plot_12_lead_ecg,
    plot_roc,
    plot_pr,
    plot_confusion_matrix,
    plot_heatmap_cm
)

import wandb

SEED = 1
np.random.seed(SEED)
random.seed(SEED)
torch.manual_seed(SEED)
torch.cuda.manual_seed(SEED)

os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'

# OMI_LABEL is the 0-indexed label corresponding to occluded MI after preprocess_labels.
# Assumes preprocess_labels maps: 3=OMI (highest ordinal severity).
# Change to 0 if your label ordering is reversed (0=most severe).
OMI_LABEL = 3


# ---------------------------------------------------------------------------
# Dataset: class-aware triplet sampling
# ---------------------------------------------------------------------------

class TripletECGDataset(Dataset):
    """
    Yields (anchor, positive, negative, anchor_label) triplets.

    Anchor and positive are drawn from the same class.
    Negative is drawn from a different class.

    ordinal_hard_ratio controls what fraction of negatives are drawn from
    the class adjacent to the anchor (harder negative) vs a random other class.
    """

    def __init__(self, X, y, n_triplets_per_epoch=20000, ordinal_hard_ratio=0.5):
        # Delegate to ECGDataset so that all transforms (transpose, lead selection)
        # are applied identically to what the rest of the pipeline does.
        dummy_y = np.expand_dims(np.asarray(y).ravel(), 1)
        self._ecg = ECGDataset(X, dummy_y)
        self.y = np.asarray(y).ravel()
        self.classes = np.unique(self.y)
        self.class_indices = {int(c): np.where(self.y == c)[0] for c in self.classes}
        self.n_triplets = n_triplets_per_epoch
        self.ordinal_hard_ratio = ordinal_hard_ratio

    def __len__(self):
        return self.n_triplets

    def __getitem__(self, index):
        random.seed(index)  # makes each epoch's triplets reproducible given the same index
        anchor_class = int(random.choice(self.classes))
        other_classes = [c for c in self.classes if c != anchor_class]

        # Hard negative: adjacent class in severity ordering
        if random.random() < self.ordinal_hard_ratio:
            adjacent = [c for c in other_classes
                        if abs(c - anchor_class) == 1]
            negative_class = int(random.choice(adjacent if adjacent else other_classes))
        else:
            negative_class = int(random.choice(other_classes))

        anchor_idx, pos_idx = random.sample(list(self.class_indices[anchor_class]), 2)
        neg_idx = int(random.choice(self.class_indices[negative_class]))

        anchor = self._ecg[anchor_idx][0]
        positive = self._ecg[pos_idx][0]
        negative = self._ecg[neg_idx][0]

        return (
            anchor,
            positive,
            negative,
            torch.tensor(anchor_class, dtype=torch.long),
        )


# ---------------------------------------------------------------------------
# Model: foundation model backbone + embedding projection head
# ---------------------------------------------------------------------------

class _PassthroughDense(nn.Module):
    """
    Drop-in replacement for the foundation model's dense head.
    Passes features through unchanged but keeps a .weight attribute so that
    foundation_model.py's `deep_features.to(self.dense.weight.device)` works.
    """
    def __init__(self, in_features):
        super().__init__()
        # Non-trainable weight — only used for device detection
        self.weight = nn.Parameter(torch.zeros(1, in_features), requires_grad=False)

    def forward(self, x):
        return x


class ECGFounderEmbeddingModel(nn.Module):
    """
    Wraps ft_12lead_ECGFounder: replaces the classification head with an
    L2-normalised embedding projection.
    """

    def __init__(self, base_model, embedding_dim=128):
        super().__init__()
        # Infer feature dimension from the existing dense head weight matrix
        if hasattr(base_model.dense, 'weight'):
            in_features = base_model.dense.weight.shape[1]
        elif hasattr(base_model.dense, 'in_features'):
            in_features = base_model.dense.in_features
        else:
            raise ValueError(
                "Cannot infer feature dimension from base_model.dense. "
                "Set in_features manually."
            )

        base_model.dense = _PassthroughDense(in_features)
        self.backbone = base_model

        self.embedding_head = nn.Sequential(
            nn.Linear(in_features, embedding_dim * 2),
            nn.BatchNorm1d(embedding_dim * 2),
            nn.ReLU(),
            nn.Linear(embedding_dim * 2, embedding_dim),
        )
        self.embedding_dim = embedding_dim

    def forward(self, x):
        features = self.backbone(x)
        embedding = self.embedding_head(features)
        return F.normalize(embedding, p=2, dim=1)


# ---------------------------------------------------------------------------
# Binary OMI classification head (used only during inference phase)
# ---------------------------------------------------------------------------

class BinaryOMIHead(nn.Module):
    def __init__(self, embedding_dim=128):
        super().__init__()
        self.fc = nn.Linear(embedding_dim, 1)

    def forward(self, embeddings):
        return self.fc(embeddings)  # raw logits, apply sigmoid externally


# ---------------------------------------------------------------------------
# Utilities
# ---------------------------------------------------------------------------

def unfreeze_by_keywords(model, keywords):
    # Always keep embedding head trainable
    for param in model.embedding_head.parameters():
        param.requires_grad = True

    for name, param in model.named_parameters():
        if any(k in name for k in keywords):
            param.requires_grad = True


def print_trainable_params(model):
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Total parameters: {total_params:,}")
    print(f"Trainable parameters: {trainable_params:,} ({100*trainable_params/total_params:.2f}%)")


def save_checkpoint(state, path, prefix="triplet"):
    filename = f'{prefix}_checkpoint_{state["step"]}_{state["val_metric"]:.4f}.pth'
    torch.save(state, os.path.join(path, filename))


def log_confusion_matrix(all_labels, all_preds, name, epoch=None):
    cm = confusion_matrix(all_labels, all_preds)
    fig, ax = plt.subplots(figsize=(5, 5))
    sns.heatmap(cm, annot=True, fmt=".2f", cmap="Blues",
                xticklabels=[f"Class {i}" for i in range(cm.shape[0])],
                yticklabels=[f"Class {i}" for i in range(cm.shape[0])],
                ax=ax)
    ax.set_xlabel("Predicted label")
    ax.set_ylabel("True label")
    ax.set_title(f"{name} Confusion Matrix (Epoch {epoch})")
    plt.tight_layout()
    wandb.log({f"confusion_matrix/{name}": wandb.Image(fig), "epoch": epoch})
    plt.close(fig)


def compute_distance_stats(model, dataloader, device, n_batches=20):
    """Log mean intra-class and inter-class distances to monitor embedding quality."""
    model.eval()
    embeddings, labels = [], []
    with torch.no_grad():
        for i, batch in enumerate(dataloader):
            if i >= n_batches:
                break
            anchor, *_, anchor_label = batch
            emb = model(anchor.to(device))
            embeddings.append(emb.cpu())
            labels.append(anchor_label)
    embeddings = torch.cat(embeddings)
    labels = torch.cat(labels).numpy()

    intra, inter = [], []
    for i in range(len(embeddings)):
        for j in range(i + 1, min(i + 10, len(embeddings))):
            d = (embeddings[i] - embeddings[j]).norm().item()
            if labels[i] == labels[j]:
                intra.append(d)
            else:
                inter.append(d)

    model.train()
    return np.mean(intra) if intra else 0.0, np.mean(inter) if inter else 0.0


# ---------------------------------------------------------------------------
# Argument parser
# ---------------------------------------------------------------------------

def get_parser():
    parser = argparse.ArgumentParser(description='Train triplet ECG model with binary OMI inference.')
    parser.add_argument('-l', '--train_labels', type=str, required=True)
    parser.add_argument('-t', '--test_labels', type=str, required=True)
    parser.add_argument('-c', '--cv_files', type=str, required=True)
    parser.add_argument('-d', '--data_folder', type=str, required=True)
    return parser


# ---------------------------------------------------------------------------
# Main training function
# ---------------------------------------------------------------------------

def run(args):
    print("Free mem: ", psutil.virtual_memory())

    # ── Hyperparameters ────────────────────────────────────────────────────
    BATCH_SIZE = 32
    EMBEDDING_DIM = 128
    TRIPLET_MARGIN = 0.5
    N_TRIPLETS_PER_EPOCH = 20000
    ORDINAL_HARD_RATIO = 0.5     # fraction of negatives drawn from adjacent class
    RMV_BLW = True
    STD_SCALE = False
    LOW_PASS = True
    NOTCH_FILTER = True
    MINMAX_SCALE = False
    FS = 500
    TASK = "task4"
    ECG_SAMPLE_PLOT = 102
    DATASET_DATE = "2026-04-17"

    # Progressive unfreezing schedule: (n_epochs, keyword_list | "all")
    triplet_epochs_schedule = [
        (2, []),                      # Stage 1: embedding head only
        (2, ["conv3", "conv2"]),       # Stage 2: last conv blocks
        (2, ["se_fc1", "se_fc2"]),     # Stage 3: SE block
        (2, "all"),                    # Stage 4: full fine-tune
    ]
    triplet_lr_schedule = [1e-2, 1e-3, 1e-4, 1e-5]

    # Binary OMI head training
    BINARY_EPOCHS = 5
    BINARY_LR = 1e-3
    GAMMA_POSITIVE = 0.5
    GAMMA_NEGATIVE = 0.5
    ALPHA = 0.4

    wandb.init(
        project="AIECG-MI",
        config={
            "Batch size": BATCH_SIZE,
            "Embedding dim": EMBEDDING_DIM,
            "Triplet margin": TRIPLET_MARGIN,
            "N triplets per epoch": N_TRIPLETS_PER_EPOCH,
            "Ordinal hard ratio": ORDINAL_HARD_RATIO,
            "Remove baseline wander": RMV_BLW,
            "Notch filter": NOTCH_FILTER,
            "Lowpass filter": LOW_PASS,
            "Sampling frequency": FS,
            "Dataset date": DATASET_DATE,
            "Task": TASK,
            "Phase1_loss": "TripletMarginLoss",
            "Phase2_loss": "AsymmetricFocalLoss",
            "OMI_label": OMI_LABEL,
        }
    )

    # ── Load and preprocess data ───────────────────────────────────────────
    df_train = read_label_file(args.train_labels)
    df_test = read_label_file(args.test_labels)

    train_name = "train_ecgs_all"
    test_name = "test_ecgs"

    train_path = "./data/processed/" + train_name + "_" + str(FS) + "hz.npy"
    test_path = "./data/processed/" + test_name + "_" + str(FS) + "hz.npy"

    _ = load_ecg(args.data_folder, df_train["jobID"], FS, name=train_name)
    _ = load_ecg(args.data_folder, df_test["jobID"], FS, name=test_name)

    jobid_train = np.asarray(df_train["jobID"])
    jobid_test = np.asarray(df_test["jobID"])

    X_train = np.load(train_path)
    X_test = np.load(test_path)

    print(f"Train set: {X_train.shape[0]}, Test set: {X_test.shape[0]}")

    X_train, jobid_train, df_train = inclusion_exclusion_new(X_train, jobid_train, df_train, TASK)
    X_test, jobid_test, df_test = inclusion_exclusion_new(X_test, jobid_test, df_test, TASK)

    print(f"After exclusions — Train: {X_train.shape[0]}, Test: {X_test.shape[0]}")

    if RMV_BLW:
        print("Removing baseline wander..")
        X_train = remove_baseline_wander(X_train, fs=FS)
        X_test = remove_baseline_wander(X_test, fs=FS)
        plot_12_lead_ecg(X_train[ECG_SAMPLE_PLOT], sampling_rate=FS, description="baseline_removal")

    if NOTCH_FILTER:
        print("Applying notch filter..")
        X_train = notch_filter(X_train)
        X_test = notch_filter(X_test)
        plot_12_lead_ecg(X_train[ECG_SAMPLE_PLOT], sampling_rate=FS, description="notch_filter")

    if LOW_PASS:
        print("Applying low pass filter..")
        X_train = lowpass_filter(X_train)
        X_test = lowpass_filter(X_test)
        plot_12_lead_ecg(X_train[ECG_SAMPLE_PLOT], sampling_rate=FS, description="lowpass_filter")

    if STD_SCALE:
        print("Applying standard scaler..")
        X_train = scale_pr_patient_pr_lead(X_train)
        X_test = scale_pr_patient_pr_lead(X_test)

    if MINMAX_SCALE:
        print("Applying MinMax scaler..")
        X_train = minmax_scale_pr_patient_pr_lead(X_train)
        X_test = minmax_scale_pr_patient_pr_lead(X_test)

    # ── Labels ─────────────────────────────────────────────────────────────
    y_train = preprocess_labels(df_train["label"], TASK)
    y_test = preprocess_labels(df_test["label"], TASK)

    y_test_info = df_test[["checked_bangin", "Indikasjon"]].reset_index(drop=True)

    y_train = np.asarray(y_train)
    y_test = np.asarray(y_test)

    print("Train class distribution:", np.unique(y_train, return_counts=True))
    print("Test class distribution:", np.unique(y_test, return_counts=True))

    # Binary OMI labels: 1 = OMI (label == OMI_LABEL), 0 = not OMI
    y_train_binary = (y_train == OMI_LABEL).astype(np.float32)
    y_test_binary = (y_test == OMI_LABEL).astype(np.float32)

    print(f"Binary OMI — Train positives: {y_train_binary.sum():.0f}, "
          f"Test positives: {y_test_binary.sum():.0f}")

    device = torch.device('cuda:0')
    saved_dir = './eval/'
    os.makedirs(saved_dir, exist_ok=True)

    # ── Build model ────────────────────────────────────────────────────────
    pth = './12_lead_ECGFounder.pth'
    base_model = ft_12lead_ECGFounder(device, pth, n_classes=1, linear_prob=True)
    model = ECGFounderEmbeddingModel(base_model, embedding_dim=EMBEDDING_DIM).to(device)

    # ── Phase 1: Triplet loss training ─────────────────────────────────────
    print("\n" + "=" * 60)
    print("PHASE 1: Triplet loss training")
    print("=" * 60)

    triplet_dataset = TripletECGDataset(
        X_train, y_train,
        n_triplets_per_epoch=N_TRIPLETS_PER_EPOCH,
        ordinal_hard_ratio=ORDINAL_HARD_RATIO,
    )
    triplet_loader = DataLoader(
        triplet_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=0
    )

    # Validation loader for distance monitoring (uses triplet dataset format)
    val_triplet_dataset = TripletECGDataset(
        X_test, y_test,
        n_triplets_per_epoch=2000,
        ordinal_hard_ratio=ORDINAL_HARD_RATIO,
    )
    val_triplet_loader = DataLoader(
        val_triplet_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=0
    )

    triplet_criterion = nn.TripletMarginLoss(margin=TRIPLET_MARGIN, p=2)

    # Freeze everything first; unfreeze_by_keywords will open layers progressively
    for param in model.backbone.parameters():
        param.requires_grad = False

    step = 0
    best_inter_intra_ratio = 0.0

    for stage, (n_epochs, keywords) in enumerate(triplet_epochs_schedule):
        if keywords == "all":
            for param in model.parameters():
                param.requires_grad = True
        else:
            unfreeze_by_keywords(model, keywords)

        optimizer = AdamMuon(model.parameters(), lr=triplet_lr_schedule[stage])
        print(f"\n--- Stage {stage+1}: lr={triplet_lr_schedule[stage]} ---")
        print_trainable_params(model)

        for epoch in range(n_epochs):
            model.train()
            epoch_loss = 0.0

            for batch in tqdm(triplet_loader, desc=f"Stage {stage+1} Epoch {epoch+1}"):
                anchor, positive, negative, _ = batch
                anchor = anchor.to(device)
                positive = positive.to(device)
                negative = negative.to(device)

                emb_a = model(anchor)
                emb_p = model(positive)
                emb_n = model(negative)

                loss = triplet_criterion(emb_a, emb_p, emb_n)
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

                epoch_loss += loss.item()
                step += 1

            avg_loss = epoch_loss / len(triplet_loader)
            intra_dist, inter_dist = compute_distance_stats(model, val_triplet_loader, device)
            ratio = inter_dist / (intra_dist + 1e-8)

            print(f"  loss={avg_loss:.4f} | intra={intra_dist:.4f} inter={inter_dist:.4f} ratio={ratio:.4f}")
            wandb.log({
                "phase1/triplet_loss": avg_loss,
                "phase1/intra_class_dist": intra_dist,
                "phase1/inter_class_dist": inter_dist,
                "phase1/inter_intra_ratio": ratio,
                "phase1/stage": stage + 1,
                "step": step,
            })

            if ratio > best_inter_intra_ratio:
                best_inter_intra_ratio = ratio
                save_checkpoint(
                    {"step": step, "val_metric": ratio,
                     "state_dict": model.state_dict()},
                    saved_dir, prefix="triplet"
                )
                print("  => Saved new best embedding checkpoint")

    # Reload best triplet checkpoint
    triplet_checkpoints = sorted(
        [f for f in os.listdir(saved_dir) if f.startswith("triplet_checkpoint_")]
    )
    if triplet_checkpoints:
        best_ckpt = os.path.join(saved_dir, triplet_checkpoints[-1])
        print(f"\nLoading best triplet checkpoint: {best_ckpt}")
        ckpt = torch.load(best_ckpt, map_location=device)
        model.load_state_dict(ckpt["state_dict"])

    # ── Phase 2: Binary OMI head training ──────────────────────────────────
    print("\n" + "=" * 60)
    print("PHASE 2: Binary OMI head training")
    print("=" * 60)

    # Freeze the backbone and embedding head; only train the binary head
    for param in model.parameters():
        param.requires_grad = False
    model.eval()

    binary_head = BinaryOMIHead(embedding_dim=EMBEDDING_DIM).to(device)

    y_train_bin_expanded = np.expand_dims(y_train_binary, 1)
    y_test_bin_expanded = np.expand_dims(y_test_binary, 1)

    train_bin_dataset = ECGDataset(X_train, y_train_bin_expanded)
    test_bin_dataset = ECGDataset(X_test, y_test_bin_expanded)

    train_bin_loader = DataLoader(
        train_bin_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=0
    )
    test_bin_loader = DataLoader(
        test_bin_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=0
    )

    binary_criterion = AsymmetricFocalLoss(
        gamma_pos=GAMMA_POSITIVE, gamma_neg=GAMMA_NEGATIVE, alpha=ALPHA
    )
    binary_optimizer = optim.Adam(binary_head.parameters(), lr=BINARY_LR)

    best_binary_auroc = 0.0
    binary_step = 0

    for epoch in range(BINARY_EPOCHS):
        binary_head.train()

        for batch in tqdm(train_bin_loader, desc=f"Binary head epoch {epoch+1}"):
            input_x, input_y = tuple(t.to(device) for t in batch)
            input_y = input_y.squeeze(-1)

            with torch.no_grad():
                embeddings = model(input_x)

            logits = binary_head(embeddings).squeeze(-1)
            loss = binary_criterion(logits, input_y)

            binary_optimizer.zero_grad()
            loss.backward()
            binary_optimizer.step()
            binary_step += 1

        # Evaluate at end of each epoch
        binary_head.eval()
        all_gt, all_probs = [], []
        with torch.no_grad():
            for batch in test_bin_loader:
                input_x, input_y = tuple(t.to(device) for t in batch)
                embeddings = model(input_x)
                probs = torch.sigmoid(binary_head(embeddings)).squeeze(-1)
                all_gt.append(input_y.squeeze(-1).cpu().numpy())
                all_probs.append(probs.cpu().numpy())

        all_gt = np.concatenate(all_gt)
        all_probs = np.concatenate(all_probs)

        val_auroc = roc_auc_score(all_gt, all_probs)
        val_auprc = average_precision_score(all_gt, all_probs)
        print(f"  Epoch {epoch+1}: AUROC={val_auroc:.4f} AUPRC={val_auprc:.4f}")
        wandb.log({
            "phase2/binary_auroc": val_auroc,
            "phase2/binary_auprc": val_auprc,
            "phase2/epoch": epoch + 1,
        })

        if val_auroc > best_binary_auroc:
            best_binary_auroc = val_auroc
            save_checkpoint(
                {"step": binary_step, "val_metric": val_auroc,
                 "embedding_state_dict": model.state_dict(),
                 "binary_head_state_dict": binary_head.state_dict()},
                saved_dir, prefix="binary"
            )
            print("  => Saved new best binary checkpoint")

    # Reload best binary checkpoint
    binary_checkpoints = sorted(
        [f for f in os.listdir(saved_dir) if f.startswith("binary_checkpoint_")]
    )
    if binary_checkpoints:
        best_ckpt = os.path.join(saved_dir, binary_checkpoints[-1])
        print(f"\nLoading best binary checkpoint: {best_ckpt}")
        ckpt = torch.load(best_ckpt, map_location=device)
        model.load_state_dict(ckpt["embedding_state_dict"])
        binary_head.load_state_dict(ckpt["binary_head_state_dict"])

    # ── Final evaluation ───────────────────────────────────────────────────
    print("\n" + "=" * 60)
    print("FINAL EVALUATION: Binary OMI vs not-OMI")
    print("=" * 60)

    model.eval()
    binary_head.eval()

    all_gt, all_probs = [], []
    with torch.no_grad():
        for batch in tqdm(test_bin_loader, desc="Final eval"):
            input_x, input_y = tuple(t.to(device) for t in batch)
            embeddings = model(input_x)
            probs = torch.sigmoid(binary_head(embeddings)).squeeze(-1)
            all_gt.append(input_y.squeeze(-1).cpu().numpy())
            all_probs.append(probs.cpu().numpy())

    all_gt = np.concatenate(all_gt)
    all_probs = np.concatenate(all_probs)

    # Dynamic threshold
    _, val_auroc, res_sens, res_spec, res_f1, val_auprc, val_ppv, thre = \
        binary_eval_with_dynamic_thresh(all_gt, all_probs)

    print(f"AUROC={val_auroc:.4f} AUPRC={val_auprc:.4f} "
          f"Sens={res_sens:.4f} Spec={res_spec:.4f} F1={res_f1:.4f} threshold={thre:.4f}")

    wandb.log({
        "final/AUROC": val_auroc,
        "final/AUPRC": val_auprc,
        "final/Sensitivity": res_sens,
        "final/Specificity": res_spec,
        "final/Precision": val_ppv,
        "final/F1": res_f1,
        "final/threshold": thre,
    })

    binary_preds = (all_probs >= thre).astype(int)
    log_confusion_matrix(all_gt.astype(int), binary_preds, "OMI_vs_notOMI", epoch=BINARY_EPOCHS)

    # STEMI / NSTEMI subgroup metrics
    try:
        indices_stemi = y_test_info.index[
            y_test_info["Indikasjon"].isin(["STEMI", "ingen"])
        ].tolist()
        indices_nstemi = y_test_info.index[
            y_test_info["Indikasjon"].isin(["NSTEMI", "UAP", "ingen"])
        ].tolist()

        if len(indices_stemi) > 0:
            fpr, tpr, _ = roc_curve(all_gt[indices_stemi], all_probs[indices_stemi])
            roc_stemi = auc(fpr, tpr)
            prc_stemi = average_precision_score(all_gt[indices_stemi], all_probs[indices_stemi])
            print(f"STEMI ROC-AUC: {roc_stemi:.4f}, PRC-AUC: {prc_stemi:.4f}")
            wandb.log({"final/ROC_stemi": roc_stemi, "final/PRC_stemi": prc_stemi})

        if len(indices_nstemi) > 0:
            fpr, tpr, _ = roc_curve(all_gt[indices_nstemi], all_probs[indices_nstemi])
            roc_nstemi = auc(fpr, tpr)
            prc_nstemi = average_precision_score(all_gt[indices_nstemi], all_probs[indices_nstemi])
            print(f"NSTEMI ROC-AUC: {roc_nstemi:.4f}, PRC-AUC: {prc_nstemi:.4f}")
            wandb.log({"final/ROC_nstemi": roc_nstemi, "final/PRC_nstemi": prc_nstemi})

    except Exception as e:
        warnings.warn(f"Subgroup metrics failed: {e}")

    # Save predictions CSV
    df_test["omi_prob"] = all_probs[: len(df_test)]
    df_test["omi_pred"] = binary_preds[: len(df_test)]
    df_test["omi_true"] = all_gt[: len(df_test)]

    out_csv = './reports/test_results/final_dataset/test_results_triplet_binary_omi.csv'
    os.makedirs(os.path.dirname(out_csv), exist_ok=True)
    df_test.to_csv(out_csv, index=False)
    print(f"\nSaved predictions to {out_csv}")

    shutil.rmtree(saved_dir)
    wandb.finish()


if __name__ == '__main__':
    run(get_parser().parse_args(sys.argv[1:]))
