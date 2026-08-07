import gc
import os
import sys
import argparse
import random
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import wandb
from sklearn.metrics import (
    roc_curve,
    auc,
    precision_recall_curve,
    confusion_matrix,
)

from src.models.foundation_model import ft_12lead_ECGFounder
from src.models.losses import AsymmetricFocalLossMultiLabel
from src.models.optimizers import AdamMuon
from src.data.ecg.load_data import ECGDataset, load_ecg
from src.data.ecg.preprocess import (
    read_label_file,
    preprocess_labels,
    inclusion_exclusion_new,
)
from src.data.ecg.augmentation import (
    minmax_scale_pr_patient_pr_lead,
    remove_baseline_wander,
    notch_filter,
    lowpass_filter,
)

# -----------------------------
# GLOBAL CONFIG
# -----------------------------
DEVICE = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
N_CLASSES = 1
BATCH_SIZE = 32
FS = 500
TASK = "task6"
MODEL_PATH = "./12_lead_ECGFounder.pth"

WANDB_PROJECT = "AIECG-MI"
STEMI_COLUMN  = "Indikasjon"
TARGET_PPV    = 0.5

# -----------------------------
# FIXED HYPERPARAMETERS
# -----------------------------
HP = {
    "gamma_positive": 0.59,
    "gamma_negative": 0.63,
    "alpha":          0.69,
    "initial_lr":     0.008,
    "rmv_blw":        True,
    "notch_filter":   True,
    "low_pass":       False,
    "minmax_scale":   False,
}

# Contrastive pretraining hyperparameters (used only when --contrastive is set)
CON_HP = {
    "contrastive_epochs": 2,
    "lr_contrastive":     1e-3,
    "temperature":        0.07,
    "proj_dim":           128,
    "grad_clip":          1.0,
}

# (n_epochs, layers_to_unfreeze)  — "all" means full fine-tune
EPOCHS_SCHEDULE = [
    (2, []),
    (2, ["conv3", "conv2"]),
    (2, ["se_fc1", "se_fc2"]),
    (2, "all"),
]


# -----------------------------
def unfreeze_by_keywords(model, keywords):
    for param in model.dense.parameters():
        param.requires_grad = True
    for name, param in model.named_parameters():
        if any(k in name for k in keywords):
            param.requires_grad = True


def print_trainable_params(model):
    total     = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Trainable: {trainable:,} / {total:,}  ({100*trainable/total:.2f}%)")


def predict(model, loader):
    """Return (probs, labels) as flat numpy arrays — no gradient, no threshold."""
    model.eval()
    all_preds, all_labels = [], []
    with torch.no_grad():
        for batch in loader:
            x, y = tuple(t.to(DEVICE) for t in batch)
            all_preds.append(torch.sigmoid(model(x)).cpu())
            all_labels.append(y.squeeze(-1).float().cpu())
    return (
        torch.cat(all_preds).numpy().ravel(),
        torch.cat(all_labels).numpy().ravel(),
    )


def find_ppv_threshold(preds, labels, target_ppv=TARGET_PPV):
    """Lowest threshold on `preds`/`labels` subset where PPV >= target_ppv."""
    prec, _, thresholds = precision_recall_curve(labels.astype(int), preds)
    # prec[i] corresponds to thresholds[i]; prec[-1] is the sentinel 1.0 with no threshold
    valid = np.where(prec[:-1] >= target_ppv)[0]
    if len(valid) == 0:
        return float(thresholds[-1])   # never achieves target — use most conservative
    return float(thresholds[valid[0]])  # lowest threshold that reaches target


def metrics_at_threshold(preds, labels, threshold, prefix):
    """All binary metrics at a fixed threshold, plus threshold-agnostic AUROC/AUPRC."""
    y_pred = (preds >= threshold).astype(int)
    y_true = labels.astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()

    fpr, tpr, _      = roc_curve(y_true, preds)
    roc_auc          = auc(fpr, tpr)
    prec_c, rec_c, _ = precision_recall_curve(y_true, preds)
    prc_auc          = auc(rec_c, prec_c)

    return {
        f"{prefix}/AUROC":       roc_auc,
        f"{prefix}/AUPRC":       prc_auc,
        f"{prefix}/Sensitivity": tp / (tp + fn) if (tp + fn) > 0 else 0.0,
        f"{prefix}/Specificity": tn / (tn + fp) if (tn + fp) > 0 else 0.0,
        f"{prefix}/Precision":   tp / (tp + fp) if (tp + fp) > 0 else 0.0,
        f"{prefix}/NPV":         tn / (tn + fn) if (tn + fn) > 0 else 0.0,
        f"{prefix}/threshold":   threshold,
    }


def subgroup_roc_prc(preds, labels, prefix):
    """AUROC and AUPRC for a subgroup. Returns empty dict if only one class present."""
    y_true = labels.astype(int)
    if len(np.unique(y_true)) < 2:
        return {}
    fpr, tpr, _  = roc_curve(y_true, preds)
    prec, rec, _ = precision_recall_curve(y_true, preds)
    return {
        f"{prefix}/AUROC": auc(fpr, tpr),
        f"{prefix}/AUPRC": auc(rec, prec),
    }


def save_checkpoint(state, path):
    os.makedirs(path, exist_ok=True)
    fname = f"checkpoint_{state['step']}_{state['test_auroc']:.4f}.pth"
    fpath = os.path.join(path, fname)
    torch.save(state, fpath)
    return fpath


# -----------------------------
# Contrastive pretraining components
# -----------------------------
class ECGContrastiveDataset(torch.utils.data.Dataset):
    """Returns two independently augmented views of each ECG plus its binary label."""
    def __init__(self, X, y):
        self.X = torch.FloatTensor(X.copy()).permute(0, 2, 1)  # (N,C,T)
        self.y = torch.FloatTensor(np.asarray(y)).squeeze()

    def _augment(self, x):
        x = x * (0.85 + 0.3 * torch.rand(1))
        x = x + 0.005 * torch.randn_like(x)
        x = torch.roll(x, random.randint(-250, 250), dims=-1)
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

        labels   = labels.contiguous().view(-1, 1)
        mask_pos = (labels == labels.T) & mask_self

        sim = torch.matmul(features, features.T) / self.temperature
        sim = sim - sim.max(dim=1, keepdim=True).values.detach()

        exp_sim  = torch.exp(sim) * mask_self
        log_prob = sim - torch.log(exp_sim.sum(dim=1, keepdim=True) + 1e-8)

        n_pos = mask_pos.sum(dim=1).clamp(min=1)
        return -(mask_pos * log_prob).sum(dim=1).div(n_pos).mean()


def _make_con_labels(y_binary, df):
    """Map (binary label, Indikasjon) → 3-class contrastive label.
    0 = control, 1 = target+STEMI, 2 = target+NSTEMI/other.
    Falls back to binary labels if STEMI_COLUMN is absent.
    """
    y = np.asarray(y_binary).flatten().astype(int)
    if STEMI_COLUMN not in df.columns:
        return y
    is_stemi = (df[STEMI_COLUMN].fillna("").astype(str) == "STEMI").values
    return np.where(y == 0, 0, np.where(is_stemi, 1, 2))


def contrastive_pretrain(model, X_train, y_train, df_train, global_step):
    """Phase 1: supervised contrastive pre-training of the full model."""
    feat_cache = {}

    def _store_input(module, inp, output):  # noqa: ARG001
        feat_cache["feat"] = inp[0]

    hook = model.dense.register_forward_hook(_store_input)
    with torch.no_grad():
        dummy = torch.zeros(2, X_train.shape[2], X_train.shape[1]).to(DEVICE)
        model(dummy)
    embed_dim = feat_cache["feat"].shape[1]
    hook.remove()

    proj_head = ProjectionHead(embed_dim, 512, CON_HP["proj_dim"]).to(DEVICE)
    supcon    = SupConLoss(temperature=CON_HP["temperature"])

    for param in model.parameters():
        param.requires_grad = True

    hook = model.dense.register_forward_hook(_store_input)

    optimizer  = AdamMuon(
        list(model.parameters()) + list(proj_head.parameters()),
        lr=CON_HP["lr_contrastive"], weight_decay=1e-4,
    )
    y_con = _make_con_labels(y_train, df_train)
    n_con_classes = len(np.unique(y_con))
    con_loader = torch.utils.data.DataLoader(
        ECGContrastiveDataset(X_train, y_con),
        batch_size=BATCH_SIZE, shuffle=True, num_workers=0, drop_last=True,
    )

    print(f"\n--- Contrastive pre-training ({CON_HP['contrastive_epochs']} epochs, "
          f"{n_con_classes} classes) ---")
    print_trainable_params(model)

    for epoch in range(CON_HP["contrastive_epochs"]):
        model.train(); proj_head.train()
        epoch_loss = 0.0
        for view1, view2, labels in con_loader:
            view1, view2, labels = view1.to(DEVICE), view2.to(DEVICE), labels.to(DEVICE)
            views = torch.cat([view1, view2], dim=0)
            lbl2  = torch.cat([labels, labels], dim=0)

            optimizer.zero_grad()
            model(views)
            feats = feat_cache["feat"].float()
            z     = proj_head(feats)
            loss  = supcon(z, lbl2.float())

            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                list(model.parameters()) + list(proj_head.parameters()),
                CON_HP["grad_clip"],
            )
            optimizer.step()
            epoch_loss += loss.item()

        mean_loss = epoch_loss / len(con_loader)
        lr = optimizer.param_groups[0]["lr"]
        print(f"  SupCon epoch {epoch+1}: loss={mean_loss:.4f}")
        wandb.log({
            "contrastive_loss": mean_loss,
            "contrastive_lr":   lr,
        }, step=global_step)
        global_step += 1

    hook.remove()
    del proj_head, optimizer, con_loader, feat_cache
    torch.cuda.empty_cache(); gc.collect()
    return global_step


# -----------------------------
def load_data(args):
    df_train = read_label_file(args.train_labels)
    df_test  = read_label_file(args.test_labels)

    train_name = "train_ecgs_all"
    test_name  = "test_ecgs"
    train_path = f"./data/processed/{train_name}_{FS}hz.npy"
    test_path  = f"./data/processed/{test_name}_{FS}hz.npy"

    _ = load_ecg(args.data_folder, df_train["jobID"], FS, name=train_name)
    _ = load_ecg(args.data_folder, df_test["jobID"],  FS, name=test_name)

    X_train = np.load(train_path)
    X_test  = np.load(test_path)

    jobid_train = np.asarray(df_train["jobID"])
    jobid_test  = np.asarray(df_test["jobID"])

    X_train, jobid_train, df_train = inclusion_exclusion_new(X_train, jobid_train, df_train, TASK)
    X_test,  jobid_test,  df_test  = inclusion_exclusion_new(X_test,  jobid_test,  df_test,  TASK)

    if HP["rmv_blw"]:
        X_train = remove_baseline_wander(X_train, fs=FS)
        X_test  = remove_baseline_wander(X_test,  fs=FS)
    if HP["notch_filter"]:
        X_train = notch_filter(X_train)
        X_test  = notch_filter(X_test)
    if HP["low_pass"]:
        X_train = lowpass_filter(X_train)
        X_test  = lowpass_filter(X_test)
    if HP["minmax_scale"]:
        X_train = minmax_scale_pr_patient_pr_lead(X_train)
        X_test  = minmax_scale_pr_patient_pr_lead(X_test)

    y_train = np.expand_dims(np.asarray(preprocess_labels(df_train["label"], TASK)), 1)
    y_test  = np.expand_dims(np.asarray(preprocess_labels(df_test["label"],  TASK)), 1)

    print(f"Train: {X_train.shape}, pos={int(y_train.sum())}/{len(y_train)}")
    print(f"Test:  {X_test.shape},  pos={int(y_test.sum())}/{len(y_test)}")

    return X_train, y_train, X_test, y_test, df_train.reset_index(drop=True), df_test.reset_index(drop=True)


# -----------------------------
def evaluate(model, testloader, global_step):
    model.eval()
    all_preds, all_labels = [], []

    with torch.no_grad():
        for batch in testloader:
            x, y    = tuple(t.to(DEVICE) for t in batch)
            logits  = model(x)
            probs   = torch.sigmoid(logits)
            all_preds.append(probs.cpu())
            all_labels.append(y.squeeze(-1).float().cpu())

    all_preds  = torch.cat(all_preds).numpy().ravel()
    all_labels = torch.cat(all_labels).numpy().ravel()

    y_pred_class = (all_preds >= 0.5).astype(int)
    y_true_class = all_labels.astype(int)

    fpr, tpr, _           = roc_curve(y_true_class, all_preds)
    roc_auc               = auc(fpr, tpr)
    prec, rec, _          = precision_recall_curve(y_true_class, all_preds)
    prc_auc               = auc(rec, prec)
    tn, fp, fn, tp        = confusion_matrix(y_true_class, y_pred_class, labels=[0, 1]).ravel()

    metrics = {
        "test/AUROC":       roc_auc,
        "test/AUPRC":       prc_auc,
        "test/Sensitivity": tp / (tp + fn) if (tp + fn) > 0 else 0.0,
        "test/Specificity": tn / (tn + fp) if (tn + fp) > 0 else 0.0,
        "test/Precision":   tp / (tp + fp) if (tp + fp) > 0 else 0.0,
    }
    wandb.log(metrics, step=global_step)
    return metrics, roc_auc


# -----------------------------
def train(args):
    X_train, y_train, X_test, y_test, df_train, df_test = load_data(args)

    model = ft_12lead_ECGFounder(
        DEVICE, MODEL_PATH, n_classes=N_CLASSES, linear_prob=True
    ).to(DEVICE)

    trainloader = torch.utils.data.DataLoader(
        ECGDataset(X_train, y_train), batch_size=BATCH_SIZE, shuffle=True, num_workers=0
    )
    testloader = torch.utils.data.DataLoader(
        ECGDataset(X_test, y_test), batch_size=BATCH_SIZE, shuffle=False, num_workers=0
    )

    global_step = 0

    if args.contrastive:
        global_step = contrastive_pretrain(model, X_train, y_train, df_train, global_step)

    criterion   = AsymmetricFocalLossMultiLabel(
        alpha=HP["alpha"],
        gamma_pos=HP["gamma_positive"],
        gamma_neg=HP["gamma_negative"],
    )
    lr_schedule = [HP["initial_lr"] * (1e-1 ** i) for i in range(len(EPOCHS_SCHEDULE))]

    best_auroc    = 0.0
    best_ckpt     = None
    final_metrics = {}
    saved_dir     = "./eval/"

    # Reset to fully frozen before gradual unfreezing schedule
    for param in model.parameters():
        param.requires_grad = False

    try:
        for stage, (n_epochs, keywords) in enumerate(EPOCHS_SCHEDULE):
            if keywords == "all":
                for param in model.parameters():
                    param.requires_grad = True
            else:
                unfreeze_by_keywords(model, keywords)

            optimizer = AdamMuon(model.parameters(), lr=lr_schedule[stage])
            print(f"\n--- Stage {stage+1}, lr={lr_schedule[stage]:.2e} ---")
            print_trainable_params(model)

            for epoch in range(n_epochs):
                model.train()
                for batch in trainloader:
                    x, y = tuple(t.to(DEVICE) for t in batch)
                    y    = y.squeeze(-1)
                    loss = criterion(model(x), y)
                    optimizer.zero_grad()
                    loss.backward()
                    optimizer.step()

                metrics, roc_auc = evaluate(model, testloader, global_step)
                final_metrics = metrics
                global_step  += 1

                print(f"  Stage {stage+1} Epoch {epoch+1}: AUROC = {roc_auc:.4f}")
                if roc_auc > best_auroc:
                    best_auroc = roc_auc
                    best_ckpt  = save_checkpoint({
                        "step": global_step, "test_auroc": roc_auc,
                        "state_dict": model.state_dict(),
                        "optimizer":  optimizer.state_dict(),
                    }, saved_dir)
                
            
    finally:
        torch.cuda.empty_cache()
        gc.collect()

    # Load best checkpoint for final summary eval
    if best_ckpt and os.path.exists(best_ckpt):
        model.load_state_dict(torch.load(best_ckpt, map_location=DEVICE)["state_dict"])
        print(f"\nLoaded best checkpoint: {best_ckpt}")
        final_metrics, _ = evaluate(model, testloader, global_step)
        global_step += 1

    # --- PPV-calibrated threshold on non-STEMI test subset ---
    all_preds, all_labels = predict(model, testloader)

    if STEMI_COLUMN in df_test.columns:
        stemi_col     = df_test[STEMI_COLUMN].fillna("").astype(str)
        nonstemi_mask = (stemi_col != "STEMI").values
        stemi_mask    = (stemi_col == "STEMI").values
    else:
        nonstemi_mask = np.ones(len(all_preds), dtype=bool)
        stemi_mask    = np.zeros(len(all_preds), dtype=bool)

    threshold = find_ppv_threshold(all_preds[nonstemi_mask], all_labels[nonstemi_mask])

    cal_metrics  = metrics_at_threshold(all_preds, all_labels, threshold,
                                        prefix="test/cal")
    cal_nonstemi = metrics_at_threshold(all_preds[nonstemi_mask], all_labels[nonstemi_mask],
                                        threshold, prefix="test/cal_nonstemi")

    roc_prc_stemi    = subgroup_roc_prc(all_preds[stemi_mask],    all_labels[stemi_mask],
                                        prefix="test/stemi")
    roc_prc_nonstemi = subgroup_roc_prc(all_preds[nonstemi_mask], all_labels[nonstemi_mask],
                                        prefix="test/nonstemi")

    wandb.log({**cal_metrics, **cal_nonstemi, **roc_prc_stemi, **roc_prc_nonstemi},
              step=global_step)

    print(f"\n{'='*60}")
    print("FINAL TEST RESULTS")
    print(f"{'='*60}")
    print(f"  AUROC:       {final_metrics.get('test/AUROC', 0):.4f}")
    print(f"  AUPRC:       {final_metrics.get('test/AUPRC', 0):.4f}")
    print(f"  Sensitivity: {final_metrics.get('test/Sensitivity', 0):.4f}")
    print(f"  Specificity: {final_metrics.get('test/Specificity', 0):.4f}")
    print(f"  Precision:   {final_metrics.get('test/Precision', 0):.4f}")
    print(f"  Best AUROC:  {best_auroc:.4f}")
    if roc_prc_stemi:
        print(f"\n  STEMI    (n={stemi_mask.sum()})    — "
              f"AUROC={roc_prc_stemi['test/stemi/AUROC']:.4f}  "
              f"AUPRC={roc_prc_stemi['test/stemi/AUPRC']:.4f}")
    if roc_prc_nonstemi:
        print(f"  Non-STEMI (n={nonstemi_mask.sum()}) — "
              f"AUROC={roc_prc_nonstemi['test/nonstemi/AUROC']:.4f}  "
              f"AUPRC={roc_prc_nonstemi['test/nonstemi/AUPRC']:.4f}")
    print(f"\n  PPV={TARGET_PPV} threshold (non-STEMI): {threshold:.4f}")
    print(f"  Calibrated (full test)  — "
          f"AUROC={cal_metrics['test/cal/AUROC']:.4f}  "
          f"Sens={cal_metrics['test/cal/Sensitivity']:.4f}  "
          f"Spec={cal_metrics['test/cal/Specificity']:.4f}  "
          f"PPV={cal_metrics['test/cal/Precision']:.4f}  "
          f"NPV={cal_metrics['test/cal/NPV']:.4f}")
    print(f"  Calibrated (non-STEMI) — "
          f"AUROC={cal_nonstemi['test/cal_nonstemi/AUROC']:.4f}  "
          f"Sens={cal_nonstemi['test/cal_nonstemi/Sensitivity']:.4f}  "
          f"Spec={cal_nonstemi['test/cal_nonstemi/Specificity']:.4f}  "
          f"PPV={cal_nonstemi['test/cal_nonstemi/Precision']:.4f}  "
          f"NPV={cal_nonstemi['test/cal_nonstemi/NPV']:.4f}")

    # Save per-sample test results
    model.eval()
    raw_logits = []
    with torch.no_grad():
        for batch in testloader:
            x, _ = tuple(t.to(DEVICE) for t in batch)
            raw_logits.append(model(x).cpu())
    all_logits = torch.cat(raw_logits).numpy().ravel()

    out_df = df_test.copy()
    out_df["prob_MI"]    = all_preds
    out_df["pred_label"] = (all_preds >= threshold).astype(int)
    out_df["true_label"] = all_labels.astype(int)
    out_df["logit_MI"]   = all_logits

    out_dir  = "AI-occluded-MI-ECG/reports/test_results/final_dataset"
    os.makedirs(out_dir, exist_ok=True)
    stem     = os.path.splitext(os.path.basename(args.test_labels))[0]
    out_path = os.path.join(out_dir, f"{stem}binary_results.csv")
    out_df.to_csv(out_path, index=False)
    print(f"\nTest results saved to: {out_path}")

    wandb.run.summary["best_auroc"] = best_auroc
    wandb.run.summary["threshold"]  = threshold
    for k, v in {**final_metrics, **cal_metrics, **cal_nonstemi,
                 **roc_prc_stemi, **roc_prc_nonstemi}.items():
        wandb.run.summary[k] = v


# -----------------------------
def get_parser():
    parser = argparse.ArgumentParser()
    parser.add_argument("-l", "--train_labels", type=str, required=True)
    parser.add_argument("-t", "--test_labels",  type=str, required=True)
    parser.add_argument("-d", "--data_folder",  type=str, required=True)
    parser.add_argument("--contrastive", action="store_true",
                        help="Run supervised contrastive pre-training before fine-tuning")
    return parser


# -----------------------------
if __name__ == "__main__":
    args = get_parser().parse_args(sys.argv[1:])

    con_config = CON_HP if args.contrastive else {}
    wandb.init(
        project=WANDB_PROJECT,
        name="binary_contrastive_inference" if args.contrastive else "binary_inference",
        tags=["inference", "binary"] + (["contrastive"] if args.contrastive else []),
        config={"task": TASK, **HP, **con_config},
    )

    train(args)
    wandb.finish()
