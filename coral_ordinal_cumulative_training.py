import gc
import sys
import argparse
import random
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import wandb
from sklearn.preprocessing import label_binarize
from sklearn.metrics import (
    roc_curve,
    auc,
    precision_recall_curve,
    confusion_matrix,
)

from src.models.foundation_model import ft_12lead_ECGFounder_ordinal
from src.models.losses import CoralFocalLoss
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
from coral_pytorch.dataset import levels_from_labelbatch

# -----------------------------
# GLOBAL CONFIG
# -----------------------------
DEVICE = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
N_CLASSES = 4
N_CON_CLASSES = 7        # classes 1-3 each split into STEMI / not-STEMI; class 0 unsplit
STEMI_COLUMN = "Indikasjon"  # df column; binary int/bool OR string containing "STEMI"
BATCH_SIZE = 32
FS = 500
TASK = "task4"
MODEL_PATH = "./12_lead_ECGFounder.pth"

WANDB_PROJECT = "AIECG-MI"

# -----------------------------
# FIXED HYPERPARAMETERS
# -----------------------------
HP = {
    "gamma":         [1.01, 0.53, 0.71],
    "alpha":         [0.20, 0.78, 0.85],
    "class_weights": [0.75, 0.16, 0.53],
    "initial_lr":    0.067,
    "rmv_blw":       False,
    "notch_filter":  True,
    "low_pass":      True,
    "minmax_scale":  False,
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
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Trainable: {trainable:,} / {total:,}  ({100*trainable/total:.2f}%)")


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
    """Map (ordinal 0-3, STEMI 0/1) → contrastive class 0-6.

    class 0 (unsplit)         → 0
    class 1, not-STEMI        → 1
    class 1, STEMI            → 2
    class 2, not-STEMI        → 3
    class 2, STEMI            → 4
    class 3, not-STEMI        → 5
    class 3, STEMI            → 6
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
def load_fold(args, fold_name):
    df_dev = read_label_file(args.train_labels)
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

    stemi_train = _extract_stemi(df_train)
    stemi_val   = _extract_stemi(df_val)

    return X_train, y_train, X_val, y_val, stemi_train, stemi_val


# -----------------------------
def evaluate(model, valloader):
    model.eval()
    all_preds, all_labels = [], []

    with torch.no_grad():
        for batch in valloader:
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

    metrics = {}
    class_aurocs = []

    for i in range(N_CLASSES):
        fpr, tpr, _   = roc_curve(all_labels_bin[:, i], all_preds[:, i])
        roc_auc        = auc(fpr, tpr)
        prec, rec, _  = precision_recall_curve(all_labels_bin[:, i], all_preds[:, i])
        prc_auc        = auc(rec, prec)

        y_true_bin = (all_labels == i)
        y_pred_bin = (y_pred_class == i)
        tn, fp, fn, tp = confusion_matrix(y_true_bin, y_pred_bin, labels=[0, 1]).ravel()

        metrics[f"val/class_{i}/AUROC"]       = roc_auc
        metrics[f"val/class_{i}/AUPRC"]       = prc_auc
        metrics[f"val/class_{i}/Sensitivity"] = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        metrics[f"val/class_{i}/Specificity"] = tn / (tn + fp) if (tn + fp) > 0 else 0.0
        metrics[f"val/class_{i}/Precision"]   = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        class_aurocs.append(roc_auc)

    return metrics, class_aurocs


# -----------------------------
def _preprocess(X):
    if HP["rmv_blw"]:      X = remove_baseline_wander(X, fs=FS)
    if HP["notch_filter"]: X = notch_filter(X)
    if HP["low_pass"]:     X = lowpass_filter(X)
    if HP["minmax_scale"]: X = minmax_scale_pr_patient_pr_lead(X)
    return X


def load_fold_chunk(args, fold_name, half=None):
    """Return the unique 1/5 data chunk for this fold (its Val split in k-fold CV terms).

    half=None returns the full chunk; half=0 returns the first 50%, half=1 the second 50%.
    Using Val indices gives non-overlapping chunks across folds so rounds accumulate
    genuinely new data.
    """
    df_dev   = read_label_file(args.train_labels)
    cv_split = read_cv_file(args.cv_files)

    idx = cv_split[fold_name]["Val"]   # unique chunk for this fold
    if half == 0:
        idx = idx[:len(idx) // 2]
    elif half == 1:
        idx = idx[len(idx) // 2:]
    X_dev = np.load(f"./data/processed/train_ecgs_{fold_name}_{FS}hz.npy", mmap_mode="r")
    X     = np.array(X_dev[idx])         # materialise only needed rows, then release mmap
    del X_dev

    X = _preprocess(X)

    df_chunk = df_dev.iloc[idx]
    jobids   = df_dev["jobID"].iloc[idx].values
    X, _, df_chunk = inclusion_exclusion_new(X, jobids, df_chunk, TASK)
    y     = np.expand_dims(np.asarray(preprocess_labels(df_chunk["label"], TASK)), 1)
    stemi = _extract_stemi(df_chunk)
    return X, y, stemi


def load_fold_val_only(args, fold_name):
    """Return only the validation portion of a fold (X, y)."""
    df_dev   = read_label_file(args.train_labels)
    cv_split = read_cv_file(args.cv_files)

    idx    = cv_split[fold_name]["Val"]
    X_dev  = np.load(f"./data/processed/train_ecgs_{fold_name}_{FS}hz.npy", mmap_mode="r")
    X_val  = np.array(X_dev[idx])     # materialise only the needed rows, then release mmap
    del X_dev

    X_val  = _preprocess(X_val)

    df_val = df_dev.iloc[idx]
    jobids = df_dev["jobID"].iloc[idx].values
    X_val, _, df_val = inclusion_exclusion_new(X_val, jobids, df_val, TASK)
    y_val  = np.expand_dims(np.asarray(preprocess_labels(df_val["label"], TASK)), 1)
    return X_val, y_val


# -----------------------------
def train_fold(args, fold_name, fold_idx, global_step):
    """Train one fold. Expects wandb to already be initialised by the caller."""
    prefix = f"fold_{fold_idx + 1}"
    try:
        X_train, y_train, X_val, y_val, stemi_train, stemi_val = load_fold(args, fold_name)

        model = ft_12lead_ECGFounder_ordinal(
            DEVICE, MODEL_PATH, n_classes=N_CLASSES, linear_prob=True
        ).to(DEVICE)

        trainloader = torch.utils.data.DataLoader(
            ECGDataset(X_train, y_train), batch_size=BATCH_SIZE, shuffle=True, num_workers=0
        )
        valloader = torch.utils.data.DataLoader(
            ECGDataset(X_val, y_val), batch_size=BATCH_SIZE, shuffle=False, num_workers=0
        )

        if args.contrastive:
            global_step = contrastive_pretrain(model, X_train, y_train, stemi_train, prefix, global_step)

        criterion   = CoralFocalLoss(
            gamma=HP["gamma"],
            alpha=HP["alpha"],
            importance_weights=torch.tensor(HP["class_weights"]),
        )
        lr_schedule = [HP["initial_lr"] * (1e-1 ** i) for i in range(len(EPOCHS_SCHEDULE))]

        best_auroc    = 0.0
        final_metrics = {}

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
                    y      = y.squeeze(-1).int()
                    logits = model(x)
                    levels = levels_from_labelbatch(y, N_CLASSES).to(logits.device)
                    loss   = criterion(logits, levels)
                    optimizer.zero_grad()
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                    optimizer.step()

                metrics, class_aurocs = evaluate(model, valloader)
                if metrics is None:
                    print(f"  NaN predictions at step {global_step}, skipping log")
                    global_step += 1
                    continue

                wandb.log({f"{prefix}/{k}": v for k, v in metrics.items()}, step=global_step)
                final_metrics  = metrics
                global_step   += 1

                target_auroc = class_aurocs[3]
                print(f"  Epoch {epoch+1}: class-3 AUROC = {target_auroc:.3f}")
                if target_auroc > best_auroc:
                    best_auroc = target_auroc

        wandb.run.summary[f"{prefix}/best_auroc"] = best_auroc
        return {"best_auroc": best_auroc, "final_metrics": final_metrics}, global_step

    finally:
        torch.cuda.empty_cache()
        gc.collect()


# -----------------------------
def train_cumulative_round(args, chunk_specs, valloader, round_label, global_step):
    """Train on combined chunks, evaluate on pre-loaded test loader using last-epoch model (no checkpoint).

    chunk_specs: list of (fold_name, half) where half=None means full chunk,
                 half=0 means first 50%, half=1 means second 50%.
    """
    prefix = round_label
    try:
        # Accumulate training data from all specified chunks
        X_trains, y_trains, stemi_trains = [], [], []
        for fn, half in chunk_specs:
            X_t, y_t, s_t = load_fold_chunk(args, fn, half=half)
            X_trains.append(X_t)
            y_trains.append(y_t)
            stemi_trains.append(s_t)

        X_train     = np.concatenate(X_trains,     axis=0)
        y_train     = np.concatenate(y_trains,     axis=0)
        stemi_train = np.concatenate(stemi_trains, axis=0)

        model = ft_12lead_ECGFounder_ordinal(
            DEVICE, MODEL_PATH, n_classes=N_CLASSES, linear_prob=True
        ).to(DEVICE)

        trainloader = torch.utils.data.DataLoader(
            ECGDataset(X_train, y_train), batch_size=BATCH_SIZE, shuffle=True, num_workers=0
        )

        if args.contrastive:
            global_step = contrastive_pretrain(
                model, X_train, y_train, stemi_train, prefix, global_step
            )

        criterion   = CoralFocalLoss(
            gamma=HP["gamma"],
            alpha=HP["alpha"],
            importance_weights=torch.tensor(HP["class_weights"]),
        )
        lr_schedule = [HP["initial_lr"] * (1e-1 ** i) for i in range(len(EPOCHS_SCHEDULE))]

        final_metrics = {}

        for stage, (n_epochs, keywords) in enumerate(EPOCHS_SCHEDULE):
            if keywords == "all":
                for param in model.parameters():
                    param.requires_grad = True
            else:
                unfreeze_by_keywords(model, keywords)

            optimizer = AdamMuon(model.parameters(), lr=lr_schedule[stage])
            print(f"\n--- {prefix}, Stage {stage+1}, lr={lr_schedule[stage]:.2e} ---")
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

                metrics, class_aurocs = evaluate(model, valloader)
                if metrics is None:
                    print(f"  NaN predictions at step {global_step}, skipping log")
                    global_step += 1
                    continue

                wandb.log({f"{prefix}/{k}": v for k, v in metrics.items()}, step=global_step)
                final_metrics = metrics
                global_step  += 1

                print(f"  Epoch {epoch+1}: class-3 AUROC = {class_aurocs[3]:.3f}")

        last_auroc = final_metrics.get("val/class_3/AUROC", float("nan"))
        wandb.run.summary[f"{prefix}/last_epoch_class3_auroc"] = last_auroc
        return final_metrics, global_step

    finally:
        torch.cuda.empty_cache()
        gc.collect()


# -----------------------------
def get_parser():
    parser = argparse.ArgumentParser()
    parser.add_argument("-l", "--train_labels", type=str, required=True)
    parser.add_argument("-c", "--cv_files",     type=str, required=True)
    parser.add_argument("--contrastive", action="store_true",
                        help="Run supervised contrastive pre-training before fine-tuning "
                             "(uses all 4 ordinal classes as contrastive targets)")
    return parser


# -----------------------------
if __name__ == "__main__":
    args = get_parser().parse_args(sys.argv[1:])

    cv_split   = read_cv_file(args.cv_files)
    fold_names = sorted(f for f in cv_split.keys() if f.startswith("Fold_"))
    # fold_names is expected to be ["Fold_1", "Fold_2", "Fold_3", "Fold_4", "Fold_5"]

    test_fold   = fold_names[4]   # Fold_5 — fixed held-out test set throughout
    train_folds = fold_names[:4]  # Fold_1 … Fold_4

    con_config = CON_HP if args.contrastive else {}
    wandb.init(
        project=WANDB_PROJECT,
        name="cumulative_coral_contrastive" if args.contrastive else "cumulative_coral",
        tags=["cumulative", "coral"] + (["contrastive"] if args.contrastive else []),
        config={"task": TASK, "test_fold": test_fold, **HP, **con_config},
    )

    # Load the test set once — reused across all rounds
    print(f"Loading test set from {test_fold} ...")
    X_val, y_val = load_fold_val_only(args, test_fold)
    valloader = torch.utils.data.DataLoader(
        ECGDataset(X_val, y_val), batch_size=BATCH_SIZE, shuffle=False, num_workers=0
    )

    global_step   = 0
    round_results = []

    # Build 8 rounds by splitting each training fold in two.
    # Round 2k-1: all previous folds (full) + fold k first half  → labelled "round_Xhalf"
    # Round 2k:   all previous folds (full) + fold k full         → labelled "round_Xfold"
    rounds_specs = []
    for k, fold in enumerate(train_folds):
        full_prev   = [(f, None) for f in train_folds[:k]]
        rounds_specs.append((f"round_{k+1}half", full_prev + [(fold, 0)]))
        rounds_specs.append((f"round_{k+1}fold", full_prev + [(fold, None)]))

    for round_num, (round_label, chunk_specs) in enumerate(rounds_specs, 1):
        chunk_desc = [(fn, "half" if h == 0 else "full") for fn, h in chunk_specs]

        print(f"\n{'='*60}")
        print(f"CUMULATIVE ROUND {round_num}/8")
        print(f"  Train chunks: {chunk_desc}")
        print(f"  Test fold   : {test_fold}  (last-epoch model, no checkpoint)")
        print(f"{'='*60}")

        final_metrics, global_step = train_cumulative_round(
            args, chunk_specs, valloader, round_label, global_step
        )
        round_results.append({"round_label": round_label, "final_metrics": final_metrics})
        global_step += 1  # gap between rounds in the wandb timeline

    wandb.finish()

    print("\n" + "="*60)
    print(f"CUMULATIVE TRAINING SUMMARY  (test: {test_fold}, last-epoch model)")
    print("="*60)
    for r in round_results:
        auroc = r["final_metrics"].get("val/class_3/AUROC", float("nan"))
        print(f"  {r['round_label']}:  class-3 AUROC = {auroc:.4f}")
