import gc
import os
import sys
import argparse
import random
import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.nn.functional as F
import umap
import wandb
from sklearn.preprocessing import label_binarize
from sklearn.metrics import (
    roc_curve,
    roc_auc_score,
    auc,
    average_precision_score,
    precision_recall_curve,
    confusion_matrix,
)

from src.models.foundation_model import Net1D, CoralLayer
from src.visualization.nstemi_subtyping import run_nstemi_subtyping, run_controls_vs_missed, load_median_beats
from src.models.losses import CoralFocalLoss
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
from coral_pytorch.dataset import levels_from_labelbatch
from coral_pytorch.losses import coral_loss

# -----------------------------
# GLOBAL CONFIG
# -----------------------------
DEVICE = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
N_CLASSES = 3
N_CON_CLASSES = 5        # classes 1-2 each split into STEMI / not-STEMI; class 0 unsplit
STEMI_COLUMN = "Indikasjon"  # df column; binary int/bool OR string containing "STEMI"
BATCH_SIZE = 32
FS = 500
TASK = "task4"
MODEL_PATH = "./1_lead_ECGFounder.pth"

# Single-lead setup: standard 12-lead order is I, II, III, aVR, aVL, aVF, V1-V6
LEAD_IDX = 1             # lead II
N_LEADS = 1
RESULTS_DIR = "./1_lead_results"   # all outputs of this script are written here

WANDB_PROJECT = "AIECG-MI"

SEED = 42
np.random.seed(SEED)
random.seed(SEED)
torch.manual_seed(SEED)
torch.cuda.manual_seed(SEED)
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False

# -----------------------------
# FIXED HYPERPARAMETERS
# -----------------------------
HP = {
    "gamma":         [1.03, 0.37],
    "alpha":         [0.23, 0.86],
    "class_weights": [0.75, 0.16],
    "initial_lr":    0.027, # egentlig 0.067
    "rmv_blw":       False,
    "notch_filter":  True,
    "low_pass":      False,
    "minmax_scale":  True, 
}


"""
HP = {
    "gamma":         [1.01, 0.53],
    "alpha":         [0.20, 0.78],
    "class_weights": [0.75, 0.16],
    "initial_lr":    0.01, # egentlig 0.067
    "rmv_blw":       False,
    "notch_filter":  True,
    "low_pass":      True,
    "minmax_scale":  True, # egentlig false
}
"""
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



class CoralCriterion(nn.Module):
    def forward(self, logits, levels):
        return coral_loss(logits, levels)


class ECGDataset1Lead(ECGDataset):
    """ECGDataset for single-lead input: X is (N, T, 1), returned as (1, T)."""
    def __init__(self, X, y, transform=None):
        super().__init__(X, y, transform)
        self.n_leads = N_LEADS


def ft_1lead_ECGFounder_ordinal(device, pth, n_classes, linear_prob=False):
    """1-lead ECGFounder backbone + CORAL ordinal head (dense layer re-initialised)."""
    model = Net1D(
        in_channels=N_LEADS,
        base_filters=64,
        ratio=1,
        filter_list=[64, 160, 160, 400, 400, 1024, 1024],
        m_blocks_list=[2, 2, 2, 3, 3, 4, 4],
        kernel_size=16,
        stride=2,
        groups_width=16,
        verbose=False,
        use_bn=False,
        use_do=False,
        n_classes=n_classes,
    )

    checkpoint = torch.load(pth, map_location="cpu")
    state_dict = checkpoint["state_dict"] if isinstance(checkpoint, dict) and "state_dict" in checkpoint else checkpoint
    filtered_state_dict = {k: v for k, v in state_dict.items() if not k.startswith("dense.")}
    missing, unexpected = model.load_state_dict(filtered_state_dict, strict=False)
    print(f"Loaded {pth}: {len(missing)} missing keys, {len(unexpected)} unexpected keys")

    model.dense = CoralLayer(model.dense.in_features, n_classes)

    if linear_prob:
        for name, param in model.named_parameters():
            if "dense" not in name:
                param.requires_grad = False

    return model.to(device)


# -----------------------------
def unfreeze_by_keywords(model, keywords):
    for param in model.dense.parameters():
        param.requires_grad = True
    for name, param in model.named_parameters():
        if any(k in name for k in keywords):
            param.requires_grad = True


def print_trainable_params(model):
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Trainable: {trainable:,} / {total:,}  ({100*trainable/total:.2f}%)")


def log_confusion_matrix(all_labels, all_preds, tag, step):
    cm = confusion_matrix(all_labels, all_preds)
    fig, ax = plt.subplots(figsize=(5, 5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=[f"Class {i}" for i in range(cm.shape[0])],
                yticklabels=[f"Class {i}" for i in range(cm.shape[0])],
                ax=ax)
    ax.set_xlabel("Predicted label")
    ax.set_ylabel("True label")
    ax.set_title(f"Confusion Matrix — {tag}")
    plt.tight_layout()
    wandb.log({f"confusion_matrix/{tag}": wandb.Image(fig)}, step=step)
    plt.close(fig)


def save_checkpoint(state, path):
    os.makedirs(path, exist_ok=True)
    fname = f"checkpoint_{state['step']}_{state['val_auroc']:.4f}.pth"
    fpath = os.path.join(path, fname)
    torch.save(state, fpath)
    return fpath


def extract_latent_features(model, dataloader):
    """Collect pre-classification feature vectors via a forward hook on model.dense."""
    features = []
    def _hook(module, inp, out):
        features.append(inp[0].detach().cpu().numpy())
    handle = model.dense.register_forward_hook(_hook)
    model.eval()
    with torch.no_grad():
        for batch in dataloader:
            x, _ = tuple(t.to(DEVICE) for t in batch)
            model(x)
    handle.remove()
    return np.concatenate(features, axis=0)


# -----------------------------
# Contrastive pretraining components
# -----------------------------
class ECGContrastiveDataset(torch.utils.data.Dataset):
    """Returns two independently augmented views of each ECG plus its ordinal class label (0-3)."""
    def __init__(self, X, y):
        self.X = torch.FloatTensor(X.copy()).permute(0, 2, 1)  # (N, C, T)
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
    """Supervised Contrastive Loss (Khosla et al., NeurIPS 2020).

    Works with any integer class labels — here the 4 ordinal CORAL classes.
    Samples with the same class label are treated as positives.
    """
    def __init__(self, temperature=0.07):
        super().__init__()
        self.temperature = temperature

    def forward(self, features, labels):
        """
        features : (2N, D) — two L2-normalised views per sample, stacked
        labels   : (2N,)   — ordinal class indices (0-3), replicated for both views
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


def make_contrastive_labels(y_ordinal, stemi_flags):
    """Map (ordinal 0-2, STEMI 0/1) → contrastive class 0-4.

    class 0 (unsplit)                → 0
    class 1 (merged 1+2), not-STEMI  → 1
    class 1 (merged 1+2), STEMI      → 2
    class 2 (old class 3), not-STEMI → 3
    class 2 (old class 3), STEMI     → 4
    """
    y = np.asarray(y_ordinal).flatten().astype(int)
    s = np.asarray(stemi_flags).flatten().astype(int)
    # for y==0 always → 0; for y>0 → (y-1)*2 + 1 + s
    return np.where(y == 0, 0, (y - 1) * 2 + 1 + s)


def _extract_stemi(df):
    """Return a binary int numpy array (1=STEMI) from STEMI_COLUMN."""
    col = df[STEMI_COLUMN]
    if col.dtype == bool or np.issubdtype(col.dtype, np.integer):
        return col.astype(int).values
    return col.str.contains("STEMI", case=False, na=False).astype(int).values


def contrastive_pretrain(model, X_train, y_train, stemi_train, prefix, global_step):
    """Phase 1: supervised contrastive pre-training using 7 fine-grained classes.

    Ordinal classes 1-3 are each split into STEMI / not-STEMI sub-classes;
    class 0 remains unsplit, giving N_CON_CLASSES=7 contrastive targets.
    The downstream CORAL labels (y_train, 4 classes) are unaffected.
    """
    y_con = make_contrastive_labels(y_train, stemi_train)  # shape (N,), values 0-6
    feat_cache = {}

    def _store_input(_module, inp, _output):
        feat_cache["feat"] = inp[0]

    # Probe encoder output dimension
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
    con_loader = torch.utils.data.DataLoader(
        ECGContrastiveDataset(X_train, y_con),
        batch_size=BATCH_SIZE, shuffle=True, num_workers=0, drop_last=True,
    )

    print(f"\n--- {prefix}: Contrastive pre-training ({CON_HP['contrastive_epochs']} epochs, "
          f"{N_CON_CLASSES} classes [ordinal × STEMI split]) ---")
    print_trainable_params(model)

    for epoch in range(CON_HP["contrastive_epochs"]):
        model.train(); proj_head.train()
        epoch_loss = 0.0
        for view1, view2, labels in con_loader:
            view1, view2, labels = view1.to(DEVICE), view2.to(DEVICE), labels.to(DEVICE)
            views = torch.cat([view1, view2], dim=0)
            lbl2  = torch.cat([labels, labels], dim=0)

            optimizer.zero_grad()
            with torch.no_grad():
                model(views)
            feats = feat_cache["feat"].float().detach()
            z     = proj_head(feats)
            loss  = supcon(z, lbl2.float())

            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                list(model.dense.parameters()) + list(proj_head.parameters()),
                CON_HP["grad_clip"],
            )
            optimizer.step()
            epoch_loss += loss.item()

        mean_loss = epoch_loss / len(con_loader)
        lr = optimizer.param_groups[0]["lr"]
        print(f"  SupCon epoch {epoch+1}: loss={mean_loss:.4f}")
        wandb.log({
            f"{prefix}/contrastive_loss": mean_loss,
            f"{prefix}/contrastive_lr":   lr,
        }, step=global_step)
        global_step += 1

    hook.remove()
    del proj_head, optimizer, con_loader, feat_cache
    torch.cuda.empty_cache(); gc.collect()

    # Re-freeze everything so the gradual unfreezing schedule starts from a clean state
    for param in model.parameters():
        param.requires_grad = False
    for param in model.dense.parameters():
        param.requires_grad = True

    return global_step


def coral_probs(logits):
    sig = torch.sigmoid(logits)
    prob = torch.cat([torch.ones_like(sig[:, :1]), sig], dim=1) - \
           torch.cat([sig, torch.zeros_like(sig[:, :1])], dim=1)
    return prob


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
    jobid_test_all = jobid_test.copy()

    X_train, jobid_train, df_train = inclusion_exclusion_new(X_train, jobid_train, df_train, TASK)
    X_test,  jobid_test,  df_test  = inclusion_exclusion_new(X_test,  jobid_test,  df_test,  TASK)

    # Median beats from make_median_beats.py (optional), aligned to the rows kept above
    median_test = None
    median_path = test_path.replace(".npy", "_median.npy")
    if os.path.isfile(median_path):
        median_all = load_median_beats(median_path)
        if len(median_all) == len(jobid_test_all):
            median_test = median_all[pd.Index(jobid_test_all).get_indexer(jobid_test)]
            print(f"Loaded median beats {median_path}: {median_test.shape}")
        else:
            print(f"Ignoring {median_path}: {len(median_all)} rows but the test set has {len(jobid_test_all)}")
    else:
        print(f"No median beats at {median_path} (run make_median_beats.py) -- NSTEMI subtyping will be skipped")

    # Keep only lead II -> (N, T, 1). The median beats above keep all 12 leads (analysis only).
    X_train = X_train[:, :, LEAD_IDX:LEAD_IDX + 1]
    X_test  = X_test[:,  :, LEAD_IDX:LEAD_IDX + 1]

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

    # Merge original class 1 and 2 → new class 1; original class 3 → new class 2
    y_train = np.where(y_train > 1, y_train - 1, y_train)
    y_test  = np.where(y_test  > 1, y_test  - 1, y_test)

    stemi_train = _extract_stemi(df_train)

    print(f"Train: {X_train.shape}, classes={np.unique(y_train.flatten(), return_counts=True)}")
    print(f"Test:  {X_test.shape},  classes={np.unique(y_test.flatten(),  return_counts=True)}")

    return X_train, y_train, X_test, y_test, stemi_train, df_test, median_test


# -----------------------------
def evaluate(model, testloader, df_test, global_step):
    model.eval()
    all_preds, all_labels = [], []

    with torch.no_grad():
        for batch in testloader:
            x, y = tuple(t.to(DEVICE) for t in batch)
            probs = coral_probs(model(x))
            all_preds.append(probs.cpu())
            all_labels.append(y.squeeze(-1).cpu())

    all_preds  = torch.cat(all_preds).numpy()
    all_labels = torch.cat(all_labels).numpy()

    if np.any(np.isnan(all_preds)):
        return None, None

    all_labels_bin = label_binarize(all_labels, classes=list(range(N_CLASSES)))
    y_pred_class   = np.argmax(all_preds, axis=1)
    y_true_class   = all_labels.astype(int)

    metrics = {}
    class_aurocs = []

    for i in range(N_CLASSES):
        fpr, tpr, _  = roc_curve(all_labels_bin[:, i], all_preds[:, i])
        roc_auc       = auc(fpr, tpr)
        prec, rec, _ = precision_recall_curve(all_labels_bin[:, i], all_preds[:, i])
        prc_auc       = auc(rec, prec)

        y_true_bin = (all_labels == i)
        y_pred_bin = (y_pred_class == i)
        tn, fp, fn, tp = confusion_matrix(y_true_bin, y_pred_bin, labels=[0, 1]).ravel()

        metrics[f"test/class_{i}/AUROC"]       = roc_auc
        metrics[f"test/class_{i}/AUPRC"]       = prc_auc
        metrics[f"test/class_{i}/Sensitivity"] = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        metrics[f"test/class_{i}/Specificity"] = tn / (tn + fp) if (tn + fp) > 0 else 0.0
        metrics[f"test/class_{i}/Precision"]   = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        class_aurocs.append(roc_auc)

    metrics["test/macro_AUROC"] = float(np.mean(class_aurocs))

    # STEMI / NSTEMI subgroup analysis for class 2 (emergent reperfusion)
    if df_test is not None and STEMI_COLUMN in df_test.columns:
        stemi_vals = df_test[STEMI_COLUMN].values
        idx_stemi  = np.where(stemi_vals == "STEMI")[0]
        idx_nstemi = np.where(np.isin(stemi_vals, ["NSTEMI", "UAP"]))[0]
        for grp, idx in [("STEMI", idx_stemi), ("NSTEMI", idx_nstemi)]:
            if len(idx) > 0:
                try:
                    roc_g = roc_auc_score(all_labels_bin[idx, 2], all_preds[idx, 2])
                    prc_g = average_precision_score(all_labels_bin[idx, 2], all_preds[idx, 2])
                    metrics[f"test/class_2/{grp}_AUROC"] = roc_g
                    metrics[f"test/class_2/{grp}_AUPRC"] = prc_g
                except ValueError:
                    pass

    wandb.log(metrics, step=global_step)
    log_confusion_matrix(y_true_class, y_pred_class, "test", global_step)

    return metrics, class_aurocs


# -----------------------------
def train(args):
    X_train, y_train, X_test, y_test, stemi_train, df_test, median_test = load_data(args)

    model = ft_1lead_ECGFounder_ordinal(
        DEVICE, MODEL_PATH, n_classes=N_CLASSES, linear_prob=True
    ).to(DEVICE)

    _g = torch.Generator()
    _g.manual_seed(SEED)
    trainloader = torch.utils.data.DataLoader(
        ECGDataset1Lead(X_train, y_train), batch_size=BATCH_SIZE, shuffle=True, num_workers=0,
        generator=_g,
    )
    testloader = torch.utils.data.DataLoader(
        ECGDataset1Lead(X_test, y_test), batch_size=BATCH_SIZE, shuffle=False, num_workers=0
    )

    global_step = 0

    if args.contrastive:
        global_step = contrastive_pretrain(model, X_train, y_train, stemi_train, "train", global_step)

    criterion = CoralCriterion()
    #criterion   = CoralFocalLoss(
    #    gamma=HP["gamma"],
    #    alpha=HP["alpha"],
    #    importance_weights=torch.tensor(HP["class_weights"]),
    #)
    lr_schedule = [HP["initial_lr"] * (1e-1 ** i) for i in range(len(EPOCHS_SCHEDULE))]

    final_metrics = {}
    saved_dir     = os.path.join(RESULTS_DIR, "eval")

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
                    y      = y.squeeze(-1).int()
                    logits = model(x)
                    levels = levels_from_labelbatch(y, N_CLASSES).to(logits.device)
                    loss   = criterion(logits, levels)
                    optimizer.zero_grad()
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                    optimizer.step()
                    wandb.log({"train/loss": loss.item(), "train/lr": lr_schedule[stage]},
                              step=global_step)

                metrics, class_aurocs = evaluate(model, testloader, df_test, global_step)
                if metrics is None:
                    print(f"  NaN predictions at step {global_step}, skipping log")
                    global_step += 1
                    continue

                macro_auroc   = metrics["test/macro_AUROC"]
                final_metrics = metrics
                global_step  += 1

                print(f"  Stage {stage+1} Epoch {epoch+1}: macro-AUROC={macro_auroc:.4f}  "
                      + "  ".join(f"C{i}={class_aurocs[i]:.3f}" for i in range(N_CLASSES)))

    finally:
        torch.cuda.empty_cache()
        gc.collect()

    print(f"\n{'='*60}")
    print("FINAL TEST RESULTS")
    print(f"{'='*60}")
    for i in range(N_CLASSES):
        print(f"  Class {i}: "
              f"AUROC={final_metrics.get(f'test/class_{i}/AUROC', 0):.4f}  "
              f"AUPRC={final_metrics.get(f'test/class_{i}/AUPRC', 0):.4f}  "
              f"Sens={final_metrics.get(f'test/class_{i}/Sensitivity', 0):.4f}  "
              f"Spec={final_metrics.get(f'test/class_{i}/Specificity', 0):.4f}  "
              f"Prec={final_metrics.get(f'test/class_{i}/Precision', 0):.4f}")
    for grp in ("STEMI", "NSTEMI"):
        key = f"test/class_2/{grp}_AUROC"
        if key in final_metrics:
            print(f"  Class 2 {grp}: AUROC={final_metrics[key]:.4f}  "
                  f"AUPRC={final_metrics.get(f'test/class_2/{grp}_AUPRC', 0):.4f}")
    print(f"  Macro AUROC: {final_metrics.get('test/macro_AUROC', 0):.4f}")

    # Save per-sample test results
    model.eval()
    raw_preds, raw_logits, raw_labels = [], [], []
    with torch.no_grad():
        for batch in testloader:
            x, y = tuple(t.to(DEVICE) for t in batch)
            logits = model(x)
            raw_preds.append(coral_probs(logits).cpu())
            raw_logits.append(logits.cpu())
            raw_labels.append(y.squeeze(-1).cpu())
    all_probs  = torch.cat(raw_preds).numpy()   # (N, 4)
    all_logits = torch.cat(raw_logits).numpy()  # (N, N_CLASSES-1)
    all_labels = torch.cat(raw_labels).numpy()  # (N,)

    out_df = df_test.reset_index(drop=True).copy()
    out_df["prob_MI"]    = all_probs[:, 2]
    out_df["pred_label"] = np.argmax(all_probs, axis=1)
    out_df["true_label"] = all_labels.astype(int)
    for i in range(all_logits.shape[1]):
        out_df[f"logit_{i}"] = all_logits[:, i]
    for i in range(all_probs.shape[1]):
        out_df[f"prob_class_{i}"] = all_probs[:, i]

    out_dir  = os.path.join(RESULTS_DIR, "test_results")
    os.makedirs(out_dir, exist_ok=True)
    stem     = os.path.splitext(os.path.basename(args.test_labels))[0]
    out_path = os.path.join(out_dir, f"{stem}ordinal_results.csv")
    out_df.to_csv(out_path, index=False)
    print(f"\nTest results saved to: {out_path}")

    # ── Save final model weights ──────────────────────────────────────────────
    os.makedirs(saved_dir, exist_ok=True)
    final_model_path = os.path.join(saved_dir, "final_model.pth")
    torch.save(model.state_dict(), final_model_path)
    print(f"\nFinal model weights saved to: {final_model_path}")

    model_artifact = wandb.Artifact(
        "coral_ordinal_final_model", type="model",
        description="Final CORAL ordinal model state dict (last training epoch)",
    )
    model_artifact.add_file(final_model_path)
    wandb.log_artifact(model_artifact)
    print("Final model weights uploaded to W&B as artifact")

    # ── UMAP of test-set latent space ─────────────────────────────────────────
    print("\nExtracting latent features for UMAP...")
    latent = extract_latent_features(model, testloader)

    print("Fitting UMAP...")
    reducer   = umap.UMAP(n_components=2, random_state=SEED)
    embedding = reducer.fit_transform(latent)

    base_names  = ["Controls", "Current routines / Urgent evaluation"]
    base_colors = ["tab:blue", "tab:orange"]
    fig, ax     = plt.subplots(figsize=(8, 6))
    y_test_flat = y_test.flatten().astype(int)

    for i, (name, color) in enumerate(zip(base_names, base_colors)):
        mask = y_test_flat == i
        ax.scatter(
            embedding[mask, 0], embedding[mask, 1],
            color=color, label=name, alpha=0.6, s=10, linewidths=0,
        )

    mask3 = y_test_flat == 2
    if df_test is not None and STEMI_COLUMN in df_test.columns:
        indikasjon = df_test.reset_index(drop=True)[STEMI_COLUMN]
        if indikasjon.dtype == bool or np.issubdtype(indikasjon.dtype, np.integer):
            stemi_mask  = mask3 & (indikasjon.values.astype(int) == 1)
            nstemi_mask = mask3 & (indikasjon.values.astype(int) == 0)
            other3_mask = np.zeros(len(mask3), dtype=bool)
        else:
            ind_up      = indikasjon.str.upper()
            stemi_mask  = mask3 & (ind_up == "STEMI").values
            nstemi_mask = mask3 & ind_up.isin(["NSTEMI", "UAP"]).values
            other3_mask = mask3 & ~stemi_mask & ~nstemi_mask
        nstemi_all_mask = nstemi_mask | other3_mask
        ax.scatter(
            embedding[nstemi_all_mask, 0], embedding[nstemi_all_mask, 1],
            color="tab:red", label="Emergent reperfusion — NSTEMI",
            alpha=0.6, s=10, linewidths=0,
        )
        ax.scatter(
            embedding[stemi_mask, 0], embedding[stemi_mask, 1],
            color="tab:purple", label="Emergent reperfusion — STEMI",
            alpha=0.6, s=10, linewidths=0,
        )
    else:
        ax.scatter(
            embedding[mask3, 0], embedding[mask3, 1],
            color="tab:red", label="Emergent reperfusion",
            alpha=0.6, s=10, linewidths=0,
        )

    ax.set_title("UMAP — Test Set Latent Space")
    ax.set_xlabel("UMAP Feature 1")
    ax.set_ylabel("UMAP Feature 2")
    ax.legend(loc="best", markerscale=3, framealpha=0.7)
    plt.tight_layout()

    fig_dir = os.path.join(RESULTS_DIR, "figures")
    os.makedirs(fig_dir, exist_ok=True)
    umap_path = os.path.join(fig_dir, "umap_coral_ordinal_test.png")
    plt.savefig(umap_path, dpi=150)
    wandb.log({"umap_latent_test": wandb.Image(fig)}, step=global_step)
    plt.close(fig)
    print(f"Saved UMAP to {umap_path}")

    # ── OMI subtyping from the median beats (only if make_median_beats.py has been run) ──
    # Only true class-2 (OMI) recordings are analysed; NSTEMI and STEMI are clustered separately.
    if median_test is not None:
        paths = run_controls_vs_missed(
            df_test, y_test_flat, np.argmax(all_probs, axis=1), median_test,
            os.path.join(fig_dir, "omi_subtyping"), stemi_column=STEMI_COLUMN, fs=FS,
        )
        for key, p in paths.items():
            wandb.log({f"omi_subtyping/{key}": wandb.Image(p)}, step=global_step)

        for group in ("NSTEMI", "STEMI"):
            paths = run_nstemi_subtyping(
                None, df_test, y_test_flat, np.argmax(all_probs, axis=1), embedding,
                os.path.join(fig_dir, "omi_subtyping"),
                stemi_column=STEMI_COLUMN, class_names=base_names + ["Emergent reperfusion"],
                fs=FS, seed=SEED, median_beats=median_test, group=group,
            )
            for key, p in paths.items():
                if p.endswith(".png"):
                    wandb.log({f"omi_subtyping/{group}/{key}": wandb.Image(p)}, step=global_step)

    wandb.run.summary["final_macro_auroc"] = final_metrics.get("test/macro_AUROC", 0)
    for k, v in final_metrics.items():
        wandb.run.summary[k] = v


# -----------------------------
def get_parser():
    parser = argparse.ArgumentParser()
    parser.add_argument("-l", "--train_labels", type=str, required=True)
    parser.add_argument("-t", "--test_labels",  type=str, required=True)
    parser.add_argument("-d", "--data_folder",  type=str, required=True)
    parser.add_argument("--contrastive", action="store_true",
                        help="Run supervised contrastive pre-training before fine-tuning "
                             "(uses 7 ordinal×STEMI classes as contrastive targets)")
    return parser


# -----------------------------
if __name__ == "__main__":
    args = get_parser().parse_args(sys.argv[1:])

    con_config = CON_HP if args.contrastive else {}
    wandb.init(
        project=WANDB_PROJECT,
        name="coral_contrastive_inference_1lead" if args.contrastive else "coral_inference_1lead",
        tags=["inference", "coral", "1lead", "leadII"] + (["contrastive"] if args.contrastive else []),
        config={"task": TASK, "lead_idx": LEAD_IDX, "pretrained": MODEL_PATH, **HP, **con_config},
    )

    train(args)
    wandb.finish()