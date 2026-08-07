import gc
import sys
import argparse
import numpy as np
import torch
import wandb
from sklearn.preprocessing import label_binarize
from sklearn.metrics import (
    roc_curve,
    auc,
    precision_recall_curve,
    confusion_matrix,
)

from src.models.foundation_model import ft_12lead_ECGFounder_categorical
from src.models.losses import MultiClassFocalLoss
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
BATCH_SIZE = 32
FS = 500
TASK = "task5"
MODEL_PATH = "./12_lead_ECGFounder.pth"

WANDB_PROJECT = "AIECG-MI"

# -----------------------------
# FIXED HYPERPARAMETERS
# -----------------------------
HP = {
    "gamma":         [1.0, 1.0, 1.0],
    "alpha":         [0.74, 0.80, 0.45],
    "class_weights": [0.0009, 0.93, 0.63],
    "initial_lr":    0.05,
    "rmv_blw":       False,
    "notch_filter":  True,
    "low_pass":      False,
    "minmax_scale":  False,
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

    return X_train, y_train, X_val, y_val


# -----------------------------
def evaluate(model, valloader):
    model.eval()
    all_preds, all_labels = [], []

    with torch.no_grad():
        for batch in valloader:
            x, y = tuple(t.to(DEVICE) for t in batch)
            probs = model(x)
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
        fpr, tpr, _  = roc_curve(all_labels_bin[:, i], all_preds[:, i])
        roc_auc       = auc(fpr, tpr)
        prec, rec, _ = precision_recall_curve(all_labels_bin[:, i], all_preds[:, i])
        prc_auc       = auc(rec, prec)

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
def train_fold(args, fold_name, fold_idx, global_step):
    """Train one fold. Expects wandb to already be initialised by the caller."""
    prefix = f"fold_{fold_idx + 1}"
    try:
        X_train, y_train, X_val, y_val = load_fold(args, fold_name)

        model = ft_12lead_ECGFounder_categorical(
            DEVICE, MODEL_PATH, n_classes=N_CLASSES, linear_prob=True
        ).to(DEVICE)

        trainloader = torch.utils.data.DataLoader(
            ECGDataset(X_train, y_train), batch_size=BATCH_SIZE, shuffle=True, num_workers=0
        )
        valloader = torch.utils.data.DataLoader(
            ECGDataset(X_val, y_val), batch_size=BATCH_SIZE, shuffle=False, num_workers=0
        )

        criterion = MultiClassFocalLoss(
            alpha=HP["alpha"],
            gamma=HP["gamma"],
            weight=torch.tensor(HP["class_weights"]),
        ).to(DEVICE)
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
                final_metrics = metrics
                global_step  += 1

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
def get_parser():
    parser = argparse.ArgumentParser()
    parser.add_argument("-l", "--train_labels", type=str, required=True)
    parser.add_argument("-c", "--cv_files",     type=str, required=True)
    return parser


# -----------------------------
if __name__ == "__main__":
    args = get_parser().parse_args(sys.argv[1:])

    cv_split   = read_cv_file(args.cv_files)
    fold_names = sorted(f for f in cv_split.keys() if f.startswith("Fold_"))

    wandb.init(
        project=WANDB_PROJECT,
        name="5fold_categorical",
        tags=["5fold", "categorical"],
        config={"task": TASK, **HP},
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
    metric_keys    = fold_results[0]["final_metrics"].keys()
    avg_metrics    = {k: float(np.mean([r["final_metrics"][k] for r in fold_results])) for k in metric_keys}
    avg_best_auroc = float(np.mean([r["best_auroc"] for r in fold_results]))

    wandb.log({f"avg/{k}": v for k, v in avg_metrics.items()}, step=global_step)
    wandb.run.summary["avg_best_auroc"] = avg_best_auroc
    wandb.finish()

    print("\n" + "="*60)
    print("5-FOLD CV SUMMARY")
    print("="*60)
    for fold_idx, result in enumerate(fold_results):
        print(f"  Fold {fold_idx+1}: best AUROC = {result['best_auroc']:.4f}")
    print(f"  Average:  best AUROC = {avg_best_auroc:.4f}")
