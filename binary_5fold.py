import gc
import sys
import argparse
import random
import numpy as np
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
from src.data.ecg.load_data import ECGDataset, read_cv_file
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

WANDB_PROJECT  = "AIECG-MI"
STEMI_COLUMN   = "Indikasjon"
TARGET_PPV     = 0.5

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

    fpr, tpr, _    = roc_curve(y_true, preds)
    roc_auc        = auc(fpr, tpr)
    prec_c, rec_c, _ = precision_recall_curve(y_true, preds)
    prc_auc        = auc(rec_c, prec_c)

    return {
        f"{prefix}/AUROC":       roc_auc,
        f"{prefix}/AUPRC":       prc_auc,
        f"{prefix}/Sensitivity": tp / (tp + fn) if (tp + fn) > 0 else 0.0,
        f"{prefix}/Specificity": tn / (tn + fp) if (tn + fp) > 0 else 0.0,
        f"{prefix}/Precision":   tp / (tp + fp) if (tp + fp) > 0 else 0.0,
        f"{prefix}/NPV":         tn / (tn + fn) if (tn + fn) > 0 else 0.0,
        f"{prefix}/threshold":   threshold,
    }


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


def contrastive_pretrain(model, X_train, y_train, prefix, global_step):
    """Phase 1: supervised contrastive pre-training of the projection head."""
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
    con_loader = torch.utils.data.DataLoader(
        ECGContrastiveDataset(X_train, y_train),
        batch_size=BATCH_SIZE, shuffle=True, num_workers=0, drop_last=True,
    )

    print(f"\n--- {prefix}: Contrastive pre-training ({CON_HP['contrastive_epochs']} epochs) ---")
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
            f"{prefix}/contrastive_loss": mean_loss,
            f"{prefix}/contrastive_lr":   lr,
        }, step=global_step)
        global_step += 1

    hook.remove()
    del proj_head, optimizer, con_loader, feat_cache
    torch.cuda.empty_cache(); gc.collect()
    return global_step


# -----------------------------
def load_fold(args, fold_name):
    df_dev   = read_label_file(args.train_labels)
    cv_split = read_cv_file(args.cv_files)

    train_path = f"./data/processed/train_ecgs_{fold_name}_{FS}hz.npy"
    X_dev = np.load(train_path)

    if HP["rmv_blw"]:
        X_dev = remove_baseline_wander(X_dev, fs=FS)
    if HP["notch_filter"]:
        X_dev = notch_filter(X_dev)
    if HP["low_pass"]:
        X_dev = lowpass_filter(X_dev)
    if HP["minmax_scale"]:
        X_dev = minmax_scale_pr_patient_pr_lead(X_dev)

    train_idx = cv_split[fold_name]["Train"]
    val_idx   = cv_split[fold_name]["Val"]

    df_train = df_dev.iloc[train_idx]
    df_val   = df_dev.iloc[val_idx]
    X_train  = X_dev[train_idx]
    X_val    = X_dev[val_idx]

    jobid_train = df_dev["jobID"].iloc[train_idx].values
    jobid_val   = df_dev["jobID"].iloc[val_idx].values

    X_train, jobid_train, df_train = inclusion_exclusion_new(X_train, jobid_train, df_train, TASK)
    X_val,   jobid_val,   df_val   = inclusion_exclusion_new(X_val,   jobid_val,   df_val,   TASK)

    y_train = np.expand_dims(np.asarray(preprocess_labels(df_train["label"], TASK)), 1)
    y_val   = np.expand_dims(np.asarray(preprocess_labels(df_val["label"],   TASK)), 1)

    return X_train, y_train, X_val, y_val, df_val.reset_index(drop=True)


# -----------------------------
def evaluate(model, valloader):
    model.eval()
    all_preds, all_labels = [], []

    with torch.no_grad():
        for batch in valloader:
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
        "val/AUROC":       roc_auc,
        "val/AUPRC":       prc_auc,
        "val/Sensitivity": tp / (tp + fn) if (tp + fn) > 0 else 0.0,
        "val/Specificity": tn / (tn + fp) if (tn + fp) > 0 else 0.0,
        "val/Precision":   tp / (tp + fp) if (tp + fp) > 0 else 0.0,
    }
    return metrics, roc_auc


# -----------------------------
def train_fold(args, fold_name, fold_idx, global_step):
    """Train one fold. Expects wandb to already be initialised by the caller."""
    prefix = f"fold_{fold_idx + 1}"
    try:
        X_train, y_train, X_val, y_val, df_val = load_fold(args, fold_name)
        

        model = ft_12lead_ECGFounder(
            DEVICE, MODEL_PATH, n_classes=N_CLASSES, linear_prob=True
        ).to(DEVICE)

        trainloader = torch.utils.data.DataLoader(
            ECGDataset(X_train, y_train), batch_size=BATCH_SIZE, shuffle=True, num_workers=0
        )
        valloader = torch.utils.data.DataLoader(
            ECGDataset(X_val, y_val), batch_size=BATCH_SIZE, shuffle=False, num_workers=0
        )

        if args.contrastive:
            global_step = contrastive_pretrain(model, X_train, y_train, prefix, global_step)

        criterion   = AsymmetricFocalLossMultiLabel(
            alpha=HP["alpha"],
            gamma_pos=HP["gamma_positive"],
            gamma_neg=HP["gamma_negative"],
        )
        lr_schedule = [HP["initial_lr"] * (1e-1 ** i) for i in range(len(EPOCHS_SCHEDULE))]

        best_auroc    = 0.0
        final_metrics = {}

        # Reset to fully frozen before gradual unfreezing schedule
        for param in model.parameters():
            param.requires_grad = False

        for stage, (n_epochs, keywords) in enumerate(EPOCHS_SCHEDULE):
            if keywords == "all":
                for param in model.parameters():
                    param.requires_grad = True
            else:
                unfreeze_by_keywords(model, keywords)

            optimizer = AdamMuon(model.parameters(), lr=lr_schedule[stage])
            print(f"\n--- Fold {fold_idx+1}, Stage {stage+1}, lr={lr_schedule[stage]:.2e} ---")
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

                metrics, roc_auc = evaluate(model, valloader)
                wandb.log({f"{prefix}/{k}": v for k, v in metrics.items()}, step=global_step)
                final_metrics = metrics
                global_step  += 1

                print(f"  Epoch {epoch+1}: AUROC = {roc_auc:.3f}")
                if roc_auc > best_auroc:
                    best_auroc = roc_auc

        wandb.run.summary[f"{prefix}/best_auroc"] = best_auroc

        # --- PPV-calibrated threshold on non-STEMI subset ---
        all_preds, all_labels = predict(model, valloader)

        if STEMI_COLUMN in df_val.columns:
            stemi_col     = df_val[STEMI_COLUMN].fillna("").astype(str)
            nonstemi_mask = (stemi_col != "STEMI").values
        else:
            nonstemi_mask = np.ones(len(all_preds), dtype=bool)

        threshold = find_ppv_threshold(all_preds[nonstemi_mask], all_labels[nonstemi_mask])
        print(f"\n  PPV={TARGET_PPV} threshold (non-STEMI val subset): {threshold:.4f}")

        # Full val set at calibrated threshold
        cal_metrics = metrics_at_threshold(all_preds, all_labels, threshold,
                                           prefix=f"{prefix}/cal")
        # Non-STEMI subset at calibrated threshold
        cal_nonstemi = metrics_at_threshold(all_preds[nonstemi_mask], all_labels[nonstemi_mask],
                                            threshold, prefix=f"{prefix}/cal_nonstemi")

        wandb.log({**cal_metrics, **cal_nonstemi}, step=global_step)
        global_step += 1

        print(f"  Calibrated (full val)     — "
              f"AUROC={cal_metrics[f'{prefix}/cal/AUROC']:.4f}  "
              f"Sens={cal_metrics[f'{prefix}/cal/Sensitivity']:.4f}  "
              f"Spec={cal_metrics[f'{prefix}/cal/Specificity']:.4f}  "
              f"PPV={cal_metrics[f'{prefix}/cal/Precision']:.4f}  "
              f"NPV={cal_metrics[f'{prefix}/cal/NPV']:.4f}")
        print(f"  Calibrated (non-STEMI)    — "
              f"AUROC={cal_nonstemi[f'{prefix}/cal_nonstemi/AUROC']:.4f}  "
              f"Sens={cal_nonstemi[f'{prefix}/cal_nonstemi/Sensitivity']:.4f}  "
              f"Spec={cal_nonstemi[f'{prefix}/cal_nonstemi/Specificity']:.4f}  "
              f"PPV={cal_nonstemi[f'{prefix}/cal_nonstemi/Precision']:.4f}  "
              f"NPV={cal_nonstemi[f'{prefix}/cal_nonstemi/NPV']:.4f}")

        for k, v in {**cal_metrics, **cal_nonstemi}.items():
            wandb.run.summary[k] = v

        return {
            "best_auroc":     best_auroc,
            "final_metrics":  final_metrics,
            "cal_metrics":    cal_metrics,
            "cal_nonstemi":   cal_nonstemi,
            "threshold":      threshold,
        }, global_step

    finally:
        torch.cuda.empty_cache()
        gc.collect()


# -----------------------------
def get_parser():
    parser = argparse.ArgumentParser()
    parser.add_argument("-l", "--train_labels", type=str, required=True)
    parser.add_argument("-c", "--cv_files",     type=str, required=True)
    parser.add_argument("--contrastive", action="store_true",
                        help="Run supervised contrastive pre-training before fine-tuning")
    return parser


# -----------------------------
if __name__ == "__main__":
    args = get_parser().parse_args(sys.argv[1:])

    cv_split   = read_cv_file(args.cv_files)
    fold_names = sorted(f for f in cv_split.keys() if f.startswith("Fold_"))

    con_config = CON_HP if args.contrastive else {}
    wandb.init(
        project=WANDB_PROJECT,
        name="5fold_binary_contrastive" if args.contrastive else "5fold_binary",
        tags=["5fold", "binary"] + (["contrastive"] if args.contrastive else []),
        config={"task": TASK, **HP, **con_config},
    )

    fold_results = []
    global_step  = 0

    for fold_idx, fold_name in enumerate(fold_names):
        print(f"\n{'='*60}")
        print(f"FOLD {fold_idx+1}/{len(fold_names)}  —  {fold_name}")
        print(f"{'='*60}")
        result, global_step = train_fold(args, fold_name, fold_idx, global_step)
        fold_results.append(result)

    # --- Aggregate across folds ---
    def _avg(results, field):
        keys = results[0][field].keys()
        return {k: float(np.mean([r[field][k] for r in results])) for k in keys}

    avg_metrics    = _avg(fold_results, "final_metrics")
    avg_cal        = _avg(fold_results, "cal_metrics")
    avg_cal_ns     = _avg(fold_results, "cal_nonstemi")
    avg_best_auroc = float(np.mean([r["best_auroc"] for r in fold_results]))
    avg_threshold  = float(np.mean([r["threshold"]  for r in fold_results]))

    wandb.log({
        **{f"avg/{k}": v for k, v in avg_metrics.items()},
        **{f"avg/{k}": v for k, v in avg_cal.items()},
        **{f"avg/{k}": v for k, v in avg_cal_ns.items()},
    }, step=global_step)
    wandb.run.summary["avg_best_auroc"] = avg_best_auroc
    wandb.run.summary["avg_threshold"]  = avg_threshold
    wandb.finish()

    print("\n" + "="*60)
    print("5-FOLD CV SUMMARY")
    print("="*60)
    for fold_idx, result in enumerate(fold_results):
        cm = result["cal_metrics"]
        p  = f"fold_{fold_idx+1}/cal"
        print(f"  Fold {fold_idx+1}: best AUROC = {result['best_auroc']:.4f}  "
              f"threshold = {result['threshold']:.4f}  "
              f"cal AUROC = {cm[f'{p}/AUROC']:.4f}  "
              f"Sens = {cm[f'{p}/Sensitivity']:.4f}  "
              f"PPV = {cm[f'{p}/Precision']:.4f}")
    print(f"  Average:  best AUROC = {avg_best_auroc:.4f}  "
          f"threshold = {avg_threshold:.4f}")
