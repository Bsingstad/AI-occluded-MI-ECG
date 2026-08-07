"""
ECGFounder + Coronary Stenosis alignment training.

Architecture:
  ECG (5000x12) → ECGFounder backbone → ProjectionHead → z_ecg (128, L2-norm)
  Stenosis (20,) → SegmentAttentionEncoder (online) → z_steno (128, L2-norm)
                 → SegmentAttentionEncoder EMA (target, no grad)

Training losses:
  L = L_MI  (AsymmetricFocalLoss)
    + λ_align * InfoNCE(z_ecg, z_steno_ema_target)   ← CLIP-style, symmetric
    + λ_aux   * MSE(ecg_max_steno_pred, true_max_steno)

Inference: ECG only → z_ecg → classifier → MI logit
"""

import argparse
import os
import random
import sys
from copy import deepcopy

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm

import wandb
from sklearn.metrics import roc_auc_score, average_precision_score, roc_curve

from src.models.foundation_model import ft_12lead_ECGFounder
from src.models.losses import AsymmetricFocalLossMultiLabel
from src.models.optimizers import AdamMuon
from src.data.ecg.load_data import load_ecg, ECGDataset
from src.data.ecg.preprocess import read_label_file, inclusion_exclusion_new, preprocess_labels
from src.data.ecg.augmentation import (
    remove_baseline_wander, notch_filter, lowpass_filter,
)

SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.cuda.manual_seed(SEED)

MAX_STENOSIS_GRADE = 6.0
SEGMENT_COUNT = 20


# ── data ──────────────────────────────────────────────────────────────────────

def load_segments_df(path: str) -> pd.DataFrame:
    """Load segments CSV; col-0 = jobID, cols 1-20 = segment grades normalised to [0,1]."""
    df = pd.read_csv(path).fillna(0)
    df = df.rename(columns={df.columns[0]: "jobID"})
    seg_cols = df.columns[1: SEGMENT_COUNT + 1].tolist()
    df[seg_cols] = df[seg_cols].astype(float) / MAX_STENOSIS_GRADE
    return df[["jobID"] + seg_cols]


def align_segments(df_labels: pd.DataFrame, df_segments: pd.DataFrame) -> np.ndarray:
    """
    Left-join segment grades onto the (already-filtered) label dataframe by jobID.
    Patients not present in the segment CSV receive all-zero stenosis.
    """
    seg_cols = [c for c in df_segments.columns if c != "jobID"]
    merged = df_labels[["jobID"]].reset_index(drop=True).merge(
        df_segments, on="jobID", how="left"
    )
    n_missing = merged[seg_cols[0]].isna().sum()
    if n_missing:
        print(f"  [segments] {n_missing} patients have no segment data → filled with 0")
    return merged[seg_cols].fillna(0).values.astype(np.float32)


class ECGStenosisDataset(Dataset):
    def __init__(self, ecgs: np.ndarray, segments: np.ndarray, labels: np.ndarray):
        n = min(len(ecgs), len(segments), len(labels))
        if not (len(ecgs) == len(segments) == len(labels)):
            print(f"  [dataset] size mismatch ECG:{len(ecgs)} segs:{len(segments)} "
                  f"labels:{len(labels)} → using first {n}")
        self.ecgs     = ecgs[:n]
        self.segments = segments[:n]
        self.labels   = labels[:n]

    def __len__(self):
        return len(self.ecgs)

    def __getitem__(self, idx):
        return (
            torch.tensor(self.ecgs[idx],     dtype=torch.float32),
            torch.tensor(self.segments[idx], dtype=torch.float32),
            torch.tensor(self.labels[idx],   dtype=torch.float32),
        )


# ── segment attention encoder ─────────────────────────────────────────────────

class SegmentAttentionEncoder(nn.Module):
    """
    Treats each of the 20 coronary segments as a token.
    Self-attention discovers inter-vessel dependencies
    (e.g. proximal LAD dominates its downstream segments).
    Severity-weighted pooling gives high-stenosis segments more influence.
    """

    def __init__(self, n_segments: int = SEGMENT_COUNT, d_model: int = 64,
                 d_out: int = 128, n_heads: int = 4):
        super().__init__()
        self.input_proj = nn.Linear(1, d_model)
        self.pos_emb = nn.Embedding(n_segments, d_model)
        self.attn_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=n_heads,
            dim_feedforward=d_model * 2,
            dropout=0.1, batch_first=True, norm_first=True,
        )
        self.pool_gate = nn.Linear(d_model, 1)  # severity-weighted pooling
        self.head = nn.Sequential(
            nn.Linear(d_model, d_out),
            nn.LayerNorm(d_out),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, N = x.shape
        tokens = self.input_proj(x.unsqueeze(-1))                     # (B, N, d_model)
        tokens = tokens + self.pos_emb(torch.arange(N, device=x.device))
        tokens = self.attn_layer(tokens)                               # (B, N, d_model)
        w = torch.softmax(self.pool_gate(tokens), dim=1)              # (B, N, 1)
        pooled = (tokens * w).sum(dim=1)                               # (B, d_model)
        return self.head(pooled)                                       # (B, d_out)


# ── ECGFounder backbone wrapper ───────────────────────────────────────────────

class ECGFounderBackbone(nn.Module):
    """
    Strips the classification head (model.dense) from ft_12lead_ECGFounder
    to expose raw backbone features. The true output dim is inferred from
    dense.in_features so --ecg_out_dim never needs to be set manually.
    """

    def __init__(self, full_model: nn.Module):
        super().__init__()
        # Infer backbone output dim from the head we're about to remove
        dense = getattr(full_model, "dense", None)
        if dense is None:
            raise AttributeError(
                "ft_12lead_ECGFounder has no 'dense' attribute — "
                "check foundation_model.py and update ECGFounderBackbone."
            )
        if hasattr(dense, "in_features"):
            self.out_dim = dense.in_features
        elif hasattr(dense, "weight"):          # CoralLayer stores weight directly
            self.out_dim = dense.weight.shape[1]
        else:
            raise AttributeError("Cannot infer backbone dim from model.dense")

        # foundation_model.py accesses self.dense.weight.device directly,
        # so nn.Identity() breaks. Use a passthrough that keeps a dummy .weight.
        class _PassthroughHead(nn.Module):
            def __init__(self, ref_param: torch.Tensor):
                super().__init__()
                self.weight = nn.Parameter(
                    torch.empty(1, device=ref_param.device), requires_grad=False
                )
            def forward(self, x: torch.Tensor) -> torch.Tensor:
                return x

        ref = next(dense.parameters())
        full_model.dense = _PassthroughHead(ref)
        self.backbone = full_model

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Data stored as (B, T, C=12); Conv1d expects (B, C=12, T)
        if x.shape[1] != 12:
            x = x.permute(0, 2, 1)
        out = self.backbone(x)
        return out.flatten(1) if out.dim() > 2 else out


# ── projection head ───────────────────────────────────────────────────────────

class ProjectionHead(nn.Module):
    def __init__(self, in_dim: int, out_dim: int = 128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, 256),
            nn.GELU(),
            nn.LayerNorm(256),
            nn.Linear(256, out_dim),
            nn.LayerNorm(out_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


# ── full dual-branch model ────────────────────────────────────────────────────

class ECGStenosisModel(nn.Module):
    def __init__(self, ecg_backbone: nn.Module, ecg_out_dim: int, d: int = 128):
        super().__init__()
        self.ecg_encoder = ecg_backbone
        self.ecg_proj = ProjectionHead(ecg_out_dim, d)

        # Online stenosis encoder (receives gradients)
        self.segment_encoder = SegmentAttentionEncoder(d_out=d)

        # EMA target — momentum copy, no backprop
        self.segment_encoder_ema = deepcopy(self.segment_encoder)
        for p in self.segment_encoder_ema.parameters():
            p.requires_grad = False

        # Classify directly from full backbone features — no projection bottleneck.
        # LayerNorm first: raw backbone features (1024-d) are unnormalized and
        # cause gradient explosion without it.
        self.classifier = nn.Sequential(
            nn.LayerNorm(ecg_out_dim),
            nn.Linear(ecg_out_dim, 256), nn.GELU(), nn.Dropout(0.3),
            nn.Linear(256, 64),          nn.GELU(), nn.Dropout(0.2),
            nn.Linear(64, 1),
        )

        # Learnable InfoNCE temperature (initialised to 0.07)
        self.log_temp = nn.Parameter(torch.tensor(-2.659))  # log(0.07)

    @torch.no_grad()
    def update_ema(self, momentum: float = 0.99) -> None:
        for p_on, p_ema in zip(self.segment_encoder.parameters(),
                                self.segment_encoder_ema.parameters()):
            p_ema.data = momentum * p_ema.data + (1.0 - momentum) * p_on.data

    def forward(self, ecg: torch.Tensor, stenosis: torch.Tensor | None = None):
        ecg_feat = self.ecg_encoder(ecg)                         # (B, ecg_out_dim)
        z_ecg    = F.normalize(self.ecg_proj(ecg_feat), dim=-1)  # (B, d) — alignment only
        logit    = self.classifier(ecg_feat)                     # (B, 1) — from full features

        if stenosis is not None:
            z_steno = F.normalize(self.segment_encoder(stenosis), dim=-1)
            with torch.no_grad():
                z_target = F.normalize(self.segment_encoder_ema(stenosis), dim=-1)
            return logit, z_ecg, z_steno, z_target

        return logit


# ── metrics ───────────────────────────────────────────────────────────────────

def _eval_binary(gt, prob):
    """
    Robust binary evaluation. Labels are binarized (>0 → 1) so multi-class
    outputs from preprocess_labels are handled without crashing.
    Returns same 8-tuple as binary_eval_with_dynamic_thresh.
    """
    gt   = (np.asarray(gt).ravel() > 0).astype(int)
    prob = np.asarray(prob).ravel()
    n_nan = np.isnan(prob).sum()
    if n_nan:
        print(f"  [warn] {n_nan}/{len(prob)} NaN predictions — replacing with 0.5")
        prob = np.where(np.isnan(prob), 0.5, prob)
    auroc = roc_auc_score(gt, prob)
    auprc = average_precision_score(gt, prob)
    fpr, tpr, thresholds = roc_curve(gt, prob)
    thr = float(thresholds[np.argmax(tpr - fpr)])   # Youden's J
    pred = (prob >= thr).astype(int)
    tp = np.sum((pred == 1) & (gt == 1))
    tn = np.sum((pred == 0) & (gt == 0))
    fp = np.sum((pred == 1) & (gt == 0))
    fn = np.sum((pred == 0) & (gt == 1))
    sens = tp / (tp + fn + 1e-8)
    spec = tn / (tn + fp + 1e-8)
    ppv  = tp / (tp + fp + 1e-8)
    f1   = 2 * tp / (2 * tp + fp + fn + 1e-8)
    return None, auroc, sens, spec, f1, auprc, ppv, thr


# ── losses ────────────────────────────────────────────────────────────────────

def info_nce(z_a: torch.Tensor, z_b: torch.Tensor, log_temp: torch.Tensor) -> torch.Tensor:
    """
    Symmetric InfoNCE between z_a (ECG, online) and z_b (stenosis EMA target).
    All off-diagonal pairs in the batch serve as negatives.
    Temperature is learned; clamped to [0.01, 0.5] for stability.
    """
    temp = log_temp.exp().clamp(0.01, 0.5)
    logits = (z_a @ z_b.T) / temp          # (B, B)
    labels = torch.arange(z_a.size(0), device=z_a.device)
    return (F.cross_entropy(logits, labels) + F.cross_entropy(logits.T, labels)) / 2


def total_loss(logit, y, z_ecg, z_steno, z_target, log_temp,
               stenosis_raw, afl_criterion, lambda_align: float = 0.1):
    loss_mi   = afl_criterion(logit.squeeze(-1), y)
    max_steno = stenosis_raw.max(dim=1).values  # (B,)

    # Only align patients with meaningful stenosis (grade ≥ 2 on 0–6 scale).
    steno_mask = (max_steno >= 2.0 / MAX_STENOSIS_GRADE)
    if steno_mask.sum() >= 2:
        loss_align = info_nce(z_ecg[steno_mask], z_target[steno_mask], log_temp)
    else:
        loss_align = z_ecg.new_zeros(1).squeeze()

    total      = loss_mi + lambda_align * loss_align
    components = dict(loss=total.item(), loss_mi=loss_mi.item(),
                      loss_align=loss_align.item())
    return total, components


# ── argparse ──────────────────────────────────────────────────────────────────

def get_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="ECGFounder + Stenosis dual-branch training")
    p.add_argument("-train_segments",  "--train_segments",  required=True)
    p.add_argument("-test_segments",   "--test_segments",   required=True)
    p.add_argument("-train_labels",    "--train_labels",    required=True)
    p.add_argument("-test_labels",     "--test_labels",     required=True)
    p.add_argument("-data_folder",     "--data_folder",     required=True)
    p.add_argument("-ecgfounder_pth",  "--ecgfounder_pth",  default="./12_lead_ECGFounder.pth")
    p.add_argument("-ecg_out_dim",     "--ecg_out_dim",     type=int, default=512,
                   help="ECGFounder backbone output dimension")
    p.add_argument("-embed_dim",       "--embed_dim",       type=int, default=128)
    p.add_argument("-epochs",          "--epochs",          type=int, default=20)
    p.add_argument("-batch_size",      "--batch_size",      type=int, default=32)
    p.add_argument("-lambda_align",       "--lambda_align",       type=float, default=0.1)
    p.add_argument("-lambda_aux",         "--lambda_aux",         type=float, default=0.05)
    p.add_argument("-align_warmup_epochs","--align_warmup_epochs",type=int,   default=6,
                   help="Epochs before alignment loss reaches full lambda (linear ramp)")
    p.add_argument("-ema_momentum",    "--ema_momentum",    type=float, default=0.99)
    p.add_argument("-device",          "--device",          default="cuda:0")
    p.add_argument("-task",            "--task",            default="task6")
    p.add_argument("-saved_dir",       "--saved_dir",       default="./eval/stenosis/")
    return p


# ── training helpers ──────────────────────────────────────────────────────────

UNFREEZE_STAGES = [
    (3, []),                       # Stage 1: projection + new heads only
    (3, ["conv3", "conv2"]),       # Stage 2: last conv layers
    (3, ["se_fc1", "se_fc2"]),     # Stage 3: SE blocks
    (6, "all"),                    # Stage 4: full fine-tune
]
LR_PER_STAGE = [1e-3, 5e-4, 1e-4, 5e-5]


def set_trainable(model: ECGStenosisModel, keywords) -> None:
    for p in model.ecg_encoder.parameters():
        p.requires_grad = False
    # new heads are always trainable
    for module in [model.ecg_proj, model.segment_encoder, model.classifier]:
        for p in module.parameters():
            p.requires_grad = True
    model.log_temp.requires_grad = True

    if keywords == "all":
        for p in model.ecg_encoder.parameters():
            p.requires_grad = True
    elif keywords:
        for name, p in model.ecg_encoder.named_parameters():
            if any(k in name for k in keywords):
                p.requires_grad = True


def save_checkpoint(state: dict, path: str) -> str:
    os.makedirs(path, exist_ok=True)
    fname = os.path.join(path, "best_model.pth")   # always overwrite → easy to reload
    torch.save(state, fname)
    return fname


# ── main ──────────────────────────────────────────────────────────────────────

def run(args) -> None:
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    FS, TASK = 500, args.task
    ECG_LEN = FS * 10

    wandb.init(project="AIECG-MI-stenosis", config=vars(args))

    # ── load segment data (kept as DataFrames until after exclusions) ─────────
    df_seg_train = load_segments_df(args.train_segments)
    df_seg_test  = load_segments_df(args.test_segments)

    # ── load ECG data ────────────────────────────────────────────────────────
    df_train = read_label_file(args.train_labels)
    df_test  = read_label_file(args.test_labels)

    _ = load_ecg(args.data_folder, df_train["jobID"], FS, name="train_ecgs_all")
    _ = load_ecg(args.data_folder, df_test["jobID"],  FS, name="test_ecgs")

    X_train = np.load(f"./data/processed/train_ecgs_all_{FS}hz.npy")
    X_test  = np.load(f"./data/processed/test_ecgs_{FS}hz.npy")

    X_train, jid_train, df_train = inclusion_exclusion_new(
        X_train, np.asarray(df_train["jobID"]), df_train, TASK)
    X_test,  jid_test,  df_test  = inclusion_exclusion_new(
        X_test,  np.asarray(df_test["jobID"]),  df_test,  TASK)
    
    for X in [X_train, X_test]:
        X[:] = remove_baseline_wander(X, fs=FS)
        X[:] = notch_filter(X)
        X[:] = lowpass_filter(X)
    
    y_train = np.expand_dims(np.asarray(preprocess_labels(df_train["label"], TASK)), 1).astype(np.float32)
    y_test  = np.expand_dims(np.asarray(preprocess_labels(df_test["label"],  TASK)), 1).astype(np.float32)
    print("Train label dist:", np.unique(y_train, return_counts=True))
    print("Test  label dist:", np.unique(y_test,  return_counts=True))

    # ── align segments by jobID (correct pairing after exclusion filtering) ──
    seg_train = align_segments(df_train, df_seg_train)
    seg_test  = align_segments(df_test,  df_seg_test)

    train_ds = ECGStenosisDataset(X_train, seg_train, y_train.squeeze())
    test_ds  = ECGStenosisDataset(X_test,  seg_test,  y_test.squeeze())
    train_dl = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True,  num_workers=0)
    test_dl  = DataLoader(test_ds,  batch_size=args.batch_size, shuffle=False, num_workers=0)

    # ── build model ──────────────────────────────────────────────────────────
    full_ecg_model = ft_12lead_ECGFounder(device, args.ecgfounder_pth, 1, linear_prob=True)
    backbone = ECGFounderBackbone(full_ecg_model)
    print(f"ECGFounder backbone output dim: {backbone.out_dim}")

    model = ECGStenosisModel(backbone, ecg_out_dim=backbone.out_dim, d=args.embed_dim)
    model.to(device)

    afl = AsymmetricFocalLossMultiLabel(gamma_pos=0.5, gamma_neg=0.5, alpha=0.4)
    os.makedirs(args.saved_dir, exist_ok=True)

    best_auroc  = 0.0
    best_ckpt   = None
    step        = 0

    # ── staged training ──────────────────────────────────────────────────────
    for stage_idx, (n_epochs, keywords) in enumerate(UNFREEZE_STAGES):
        # Reload the global best before each stage (except the first) so later
        # stages build on the best weights found so far, not just end-of-stage.
        if stage_idx > 0 and best_ckpt is not None:
            model.load_state_dict(torch.load(best_ckpt, map_location=device)["state_dict"])
            print(f"  Reloaded best checkpoint (AUROC={best_auroc:.4f})")

        set_trainable(model, keywords)
        lr = LR_PER_STAGE[stage_idx]
        optimizer = AdamMuon(
            filter(lambda p: p.requires_grad, model.parameters()), lr=lr
        )
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=n_epochs, eta_min=lr / 10
        )
        print(f"\n── Stage {stage_idx + 1}: keywords={keywords!r}  lr={lr} ──")

        for epoch in range(n_epochs):
            # ── train ─────────────────────────────────────────────────────────
            model.train()
            train_losses = {k: 0.0 for k in ("loss", "loss_mi", "loss_align")}
            train_gt, train_prob = [], []

            # Curriculum: ramp alignment loss from 0 → lambda_align over warmup epochs
            global_epoch   = sum(s for s, _ in UNFREEZE_STAGES[:stage_idx]) + epoch
            lambda_align_eff = args.lambda_align * min(
                1.0, global_epoch / max(1, args.align_warmup_epochs)
            )

            for ecg, steno, label in tqdm(train_dl, desc=f"S{stage_idx+1} E{epoch+1}"):
                ecg, steno, label = ecg.to(device), steno.to(device), label.to(device)

                logit, z_ecg, z_steno, z_target = model(ecg, steno)
                if torch.isnan(logit).any():
                    print(f"  [NaN] logit at step {step} — skipping batch")
                    continue
                loss, components = total_loss(
                    logit, label, z_ecg, z_steno, z_target,
                    model.log_temp, steno, afl,
                    lambda_align=lambda_align_eff,
                )

                optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 0.5)
                optimizer.step()
                model.update_ema(args.ema_momentum)
                step += 1

                for k, v in components.items():
                    train_losses[k] += v
                train_gt.extend(label.cpu().numpy())
                train_prob.extend(torch.sigmoid(logit).detach().squeeze(-1).cpu().numpy())

            n_batches = len(train_dl)
            train_losses = {k: v / n_batches for k, v in train_losses.items()}

            train_gt   = np.array(train_gt)
            train_prob = np.array(train_prob)
            _, tr_auroc, _, _, _, tr_auprc, _, _ = \
                _eval_binary(train_gt, train_prob)

            # ── validation ───────────────────────────────────────────────────
            model.eval()
            val_gt, val_prob = [], []
            val_loss_total = 0.0
            with torch.no_grad():
                for ecg, steno, label in test_dl:
                    ecg, steno, label = ecg.to(device), steno.to(device), label.to(device)
                    logit, z_ecg, z_steno, z_target = model(ecg, steno)
                    _, comp = total_loss(
                        logit, label, z_ecg, z_steno, z_target,
                        model.log_temp, steno, afl,
                        lambda_align=args.lambda_align,
                    )
                    val_loss_total += comp["loss"]
                    val_gt.extend(label.cpu().numpy())
                    val_prob.extend(torch.sigmoid(logit).squeeze(-1).cpu().numpy())

            val_gt   = np.array(val_gt)
            val_prob = np.array(val_prob)
            val_loss_avg = val_loss_total / len(test_dl)
            _, val_auroc, sens, spec, f1, auprc, ppv, thr = \
                _eval_binary(val_gt, val_prob)

            temp = model.log_temp.exp().item()
            wandb.log({
                "epoch": epoch,
                "train/loss":       train_losses["loss"],
                "train/loss_mi":    train_losses["loss_mi"],
                "train/loss_align": train_losses["loss_align"],
                "train/AUROC":      tr_auroc,
                "train/AUPRC":      tr_auprc,
                "val/loss":         val_loss_avg,
                "val/AUROC":        val_auroc,
                "val/AUPRC":        auprc,
                "val/sensitivity":  sens,
                "val/specificity":  spec,
                "val/F1":           f1,
                "temperature":      temp,
                "lambda_align_eff": lambda_align_eff,
            }, step=step)
            print(
                f"  S{stage_idx+1} E{epoch+1} | "
                f"train loss={train_losses['loss']:.4f}  AUROC={tr_auroc:.4f}  AUPRC={tr_auprc:.4f} | "
                f"val   loss={val_loss_avg:.4f}  AUROC={val_auroc:.4f}  AUPRC={auprc:.4f}  "
                f"temp={temp:.4f}"
            )

            scheduler.step()

            if val_auroc > best_auroc:
                best_auroc = val_auroc
                best_ckpt  = save_checkpoint(
                    {"epoch": epoch, "step": step,
                     "state_dict": model.state_dict(),
                     "optimizer": optimizer.state_dict(),
                     "val_auroc": float(val_auroc)},
                    args.saved_dir,
                )
                print("  ✓ new best saved")

    wandb.finish()
    print(f"\nDone. Best val AUROC: {best_auroc:.4f}")


if __name__ == "__main__":
    run(get_parser().parse_args(sys.argv[1:]))
