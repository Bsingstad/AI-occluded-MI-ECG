import os
import gc
import sys
import argparse
import numpy as np
import torch
import optuna
import wandb
from tqdm import tqdm
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import label_binarize
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import (
    roc_curve,
    auc,
    precision_recall_curve,
    confusion_matrix
)
from coral_pytorch.losses import coral_loss

# ---- Your imports ----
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
import time

# -----------------------------
# GLOBAL CONFIG
# -----------------------------
DEVICE = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
N_CLASSES = 4
BATCH_SIZE = 32
FS = 500
TASK = "task4"
MODEL_PATH = "./12_lead_ECGFounder.pth"

WANDB_PROJECT = "AIECG-MI"


class CoralCriterion(nn.Module):
    def __init__(self, importance_weights=None):
        super().__init__()
        if importance_weights is not None:
            self.register_buffer("importance_weights", importance_weights)
        else:
            self.importance_weights = None

    def forward(self, logits, levels):
        return coral_loss(
            logits,
            levels,
            importance_weights=self.importance_weights,
        )


class OrdinalSupConLoss(nn.Module):
    """Supervised contrastive loss with ordinal-aware positives.

    margin=0: only same-class pairs are positives (standard SupCon).
    margin=1: same class + adjacent class pairs are positives, encouraging
              ordinal smoothness in the embedding space.
    """
    def __init__(self, temperature=0.07, margin=0):
        super().__init__()
        self.temperature = temperature
        self.margin = margin

    def forward(self, features, labels):
        # features: (N, D) L2-normalised
        # labels:   (N,)  integer class labels
        device = features.device
        N = features.shape[0]

        sim = torch.matmul(features, features.T) / self.temperature  # (N, N)

        labels = labels.view(-1).long()
        label_diff = torch.abs(labels.unsqueeze(0) - labels.unsqueeze(1))  # (N, N)

        pos_mask = (label_diff <= self.margin).float()
        pos_mask.fill_diagonal_(0)  # exclude self

        # All non-self pairs contribute to denominator
        denom_mask = torch.ones(N, N, device=device)
        denom_mask.fill_diagonal_(0)

        # Numerical stability
        sim_max, _ = sim.max(dim=1, keepdim=True)
        sim = sim - sim_max.detach()

        exp_sim = torch.exp(sim)
        denom = (exp_sim * denom_mask).sum(dim=1, keepdim=True)
        log_prob = sim - torch.log(denom + 1e-8)

        num_positives = pos_mask.sum(dim=1)
        loss = -(pos_mask * log_prob).sum(dim=1) / (num_positives + 1e-8)

        valid = num_positives > 0
        if not valid.any():
            return torch.tensor(0.0, device=device, requires_grad=True)
        return loss[valid].mean()


class ProjectionHead(nn.Module):
    """Two-layer MLP that projects backbone features to a contrastive embedding."""
    def __init__(self, in_dim, proj_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, in_dim),
            nn.ReLU(),
            nn.Linear(in_dim, proj_dim),
        )

    def forward(self, x):
        return F.normalize(self.net(x), dim=1)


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



# -----------------------------
def coral_probs(logits):
    sig = torch.sigmoid(logits)
    prob = torch.cat([torch.ones_like(sig[:, :1]), sig], dim=1) - \
           torch.cat([sig, torch.zeros_like(sig[:, :1])], dim=1)
    return prob


# -----------------------------
def load_single_fold(args, rmv_blw, notch, low_pass, minmax_scale):

    df_dev = read_label_file(args.train_labels)
    cv_split = read_cv_file(args.cv_files)

    fold = sorted([f for f in cv_split.keys() if f.startswith("Fold_")])[-1]

    train_name = "train_ecgs_" + fold
    train_path = "./data/processed/" + train_name + "_" + str(FS) + "hz.npy"

    X_dev = np.load(train_path)
    if rmv_blw:
        X_dev = remove_baseline_wander(X_dev, fs=FS)
    if notch:
        X_dev = notch_filter(X_dev)
    if low_pass:
        X_dev = lowpass_filter(X_dev)
    if minmax_scale:
        X_dev = minmax_scale_pr_patient_pr_lead(X_dev)

    df_train = df_dev.iloc[cv_split[fold]["Train"]]
    df_val = df_dev.iloc[cv_split[fold]["Val"]]

    X_train = X_dev[cv_split[fold]["Train"]]
    X_val = X_dev[cv_split[fold]["Val"]]

    jobid_train = df_dev["jobID"].iloc[cv_split[fold]["Train"]].values
    jobid_val = df_dev["jobID"].iloc[cv_split[fold]["Val"]].values

    X_train, jobid_train, df_train = inclusion_exclusion_new(
        X_train, jobid_train, df_train, TASK
    )
    X_val, jobid_val, df_val = inclusion_exclusion_new(
        X_val, jobid_val, df_val, TASK
    )

    y_train = preprocess_labels(df_train["label"], TASK)
    y_val = preprocess_labels(df_val["label"], TASK)

    y_train = np.expand_dims(np.asarray(y_train), 1)
    y_val = np.expand_dims(np.asarray(y_val), 1)

    return X_train, y_train, X_val, y_val


# -----------------------------
def objective(trial):

    # ---- CORAL hyperparameters ----
    class_weights = [
        trial.suggest_float(f"class_weight_{i}", 0.0, 1.0)
        for i in range(N_CLASSES - 1)
    ]
    initial_lr = trial.suggest_float("initial_lr", 1e-4, 1e-1, log=True)
    rmv_blw = trial.suggest_categorical("rmv_blw", [True, False])
    notch = trial.suggest_categorical("notch_filter", [True, False])
    low_pass = trial.suggest_categorical("low_pass", [True, False])
    minmax_scale = trial.suggest_categorical("minmax_scale", [True, False])
    epoch_1 = trial.suggest_categorical("epoch_1", [1,2,3,4])
    epoch_2 = trial.suggest_categorical("epoch_2", [1,2,3,4])
    epoch_3 = trial.suggest_categorical("epoch_3", [1,2,3,4])
    epoch_4 = trial.suggest_categorical("epoch_4", [1,2,3,4])

    # ---- Contrastive learning hyperparameters (5 tunable) ----
    temperature          = trial.suggest_float("temperature",          0.05, 0.5,  log=True)
    contrastive_weight   = trial.suggest_float("contrastive_weight",   0.01, 1.0,  log=True)
    projection_dim       = trial.suggest_categorical("projection_dim", [64, 128, 256])
    contrastive_margin   = trial.suggest_categorical("contrastive_margin", [0, 1])
    contrastive_epochs       = trial.suggest_categorical("contrastive_epochs",       [1, 2, 3, 5])

    wandb.init(
        project=WANDB_PROJECT,
        name=f"ordinal_trial_{trial.number}",
        group="optuna_coral",
        tags=["optuna", "coral", "bayesian", "contrastive"],
        config={
            "task": TASK,
            "trial_number": trial.number,
            "class_weights": class_weights,
            "initial_lr": initial_lr,
            "rmv_blw": rmv_blw,
            "notch_filter": notch,
            "low_pass": low_pass,
            "minmax_scale": minmax_scale,
            "epoch_1": epoch_1,
            "epoch_2": epoch_2,
            "epoch_3": epoch_3,
            "epoch_4": epoch_4,
            "temperature": temperature,
            "contrastive_weight": contrastive_weight,
            "projection_dim": projection_dim,
            "contrastive_margin": contrastive_margin,
            "contrastive_epochs": contrastive_epochs,
        },
        reinit=True,
    )

    feat_cache = {}
    hook_handle = None

    try:

        # ---- Load data ----
        X_train, y_train, X_val, y_val = load_single_fold(args, rmv_blw, notch, low_pass, minmax_scale)

        # ---- Build model ----
        model = ft_12lead_ECGFounder_ordinal(
            DEVICE, MODEL_PATH, n_classes=N_CLASSES, linear_prob=True
        ).to(DEVICE)

        # Register hook on model.dense to capture backbone features before the CORAL head
        # args = (module, inputs, output); inputs[0] is the backbone feature tensor
        hook_handle = model.dense.register_forward_hook(
            lambda *args: feat_cache.update({"feat": args[1][0]})
        )

        train_dataset = ECGDataset(X_train, y_train)
        val_dataset = ECGDataset(X_val, y_val)

        trainloader = torch.utils.data.DataLoader(
            train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=0
        )
        valloader = torch.utils.data.DataLoader(
            val_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=0
        )

        # ---- Probe a single batch to discover backbone feature dimension ----
        model.eval()
        with torch.no_grad():
            probe_x, _ = next(iter(trainloader))
            _ = model(probe_x.to(DEVICE))
        feat_dim = feat_cache["feat"].shape[1]

        # ---- Build contrastive components ----
        proj_head = ProjectionHead(feat_dim, projection_dim).to(DEVICE)
        contrastive_criterion = OrdinalSupConLoss(
            temperature=temperature, margin=contrastive_margin
        )

        criterion = CoralCriterion(importance_weights=torch.tensor(class_weights)).to(DEVICE)

        epochs_schedule = [
            (epoch_1, []),                    # Stage 1: only CoralLayer
            (epoch_2, ["conv3", "conv2"]),    # Stage 2: last conv layers
            (epoch_3, ["se_fc1", "se_fc2"]),  # Stage 3: SE block
            (epoch_4, "all")                  # Stage 4: full fine-tune
        ]
        lr_schedule = [initial_lr * (1e-1 ** i) for i in range(len(epochs_schedule))]

        best_auroc = 0
        cnt = 0
        print("New trial:")
        print("class weights:", class_weights)
        print(f"contrastive: temp={temperature:.3f}, weight={contrastive_weight:.3f}, "
              f"proj_dim={projection_dim}, margin={contrastive_margin}, "
              f"pretrain_epochs={contrastive_epochs}")

        # ---- Contrastive Pre-training Phase ----
        print(f"\n--- Contrastive Pre-training: {contrastive_epochs} epochs ---")
        for param in model.parameters():
            param.requires_grad = True

        con_optimizer = AdamMuon(
            list(model.parameters()) + list(proj_head.parameters()),
            lr=initial_lr,
        )

        for epoch in range(contrastive_epochs):
            model.train()
            proj_head.train()
            epoch_con_loss = 0.0
            n_batches = 0

            for batch in trainloader:
                x, y = tuple(t.to(DEVICE) for t in batch)
                y = y.squeeze(-1).int()

                _ = model(x)  # populates feat_cache["feat"] via hook
                proj = proj_head(feat_cache["feat"])
                loss = contrastive_criterion(proj, y)

                con_optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(
                    list(model.parameters()) + list(proj_head.parameters()),
                    max_norm=1.0,
                )
                con_optimizer.step()
                epoch_con_loss += loss.item()
                n_batches += 1

            avg_con_loss = epoch_con_loss / max(n_batches, 1)
            print(f"  Contrastive epoch {epoch}: loss={avg_con_loss:.4f}")
            wandb.log({"contrastive/loss": avg_con_loss}, step=cnt)
            cnt += 1

        # Re-freeze backbone before CORAL fine-tuning stages
        for param in model.parameters():
            param.requires_grad = False
        for param in model.dense.parameters():
            param.requires_grad = True

        for stage, (n_epochs, keywords) in enumerate(epochs_schedule):
            if keywords == "all":
                for param in model.parameters():
                    param.requires_grad = True
            else:
                unfreeze_by_keywords(model, keywords)

            optimizer = AdamMuon(list(model.parameters()), lr=lr_schedule[stage])
            print(f"\n--- Stage {stage+1}: lr={lr_schedule[stage]} ---")
            print_trainable_params(model)


            # ---- Training Loop ----
            for epoch in range(n_epochs):

                model.train()
                proj_head.train()

                for batch in trainloader:
                    x, y = tuple(t.to(DEVICE) for t in batch)
                    y = y.squeeze(-1).int()

                    logits = model(x)  # also populates feat_cache["feat"] via hook
                    levels = levels_from_labelbatch(y, N_CLASSES).to(logits.device)

                    coral = criterion(logits, levels)
                    loss = coral

                    optimizer.zero_grad()
                    loss.backward()

                    torch.nn.utils.clip_grad_norm_(list(model.parameters()), max_norm=1.0)

                    optimizer.step()

                # ---- Validation ----
                model.eval()
                proj_head.eval()
                all_labels = []
                all_preds = []

                with torch.no_grad():
                    for batch in valloader:
                        x, y = tuple(t.to(DEVICE) for t in batch)
                        y = y.squeeze(-1)

                        logits = model(x)
                        probs = coral_probs(logits)

                        all_preds.append(probs.cpu())
                        all_labels.append(y.cpu())

                all_preds = torch.cat(all_preds).numpy()
                all_labels = torch.cat(all_labels).numpy()

                # Convert to one-hot
                all_labels_bin = label_binarize(all_labels, classes=[0,1,2,3])

                y_pred_class = np.argmax(all_preds, axis=1)
                y_true_class = all_labels

                if np.any(np.isnan(all_preds)):
                    raise optuna.exceptions.TrialPruned()

                class_scores = []
                log_dict = {}

                for i in range(N_CLASSES):

                    # ---- ROC AUC ----
                    fpr, tpr, _ = roc_curve(all_labels_bin[:, i], all_preds[:, i])
                    roc_auc = auc(fpr, tpr)

                    # ---- PRC AUC ----
                    precision_curve, recall_curve, _ = precision_recall_curve(
                        all_labels_bin[:, i], all_preds[:, i]
                    )
                    prc_auc = auc(recall_curve, precision_curve)

                    # ---- Confusion metrics ----
                    y_true_bin = (y_true_class == i)
                    y_pred_bin = (y_pred_class == i)

                    tn, fp, fn, tp = confusion_matrix(
                        y_true_bin, y_pred_bin, labels=[0,1]
                    ).ravel()

                    sensitivity = tp / (tp + fn) if (tp + fn) > 0 else 0
                    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0
                    precision_metric = tp / (tp + fp) if (tp + fp) > 0 else 0

                    log_dict[f"val/class_{i}/AUROC"] = roc_auc
                    log_dict[f"val/class_{i}/AUPRC"] = prc_auc
                    log_dict[f"val/class_{i}/Sensitivity"] = sensitivity
                    log_dict[f"val/class_{i}/Specificity"] = specificity
                    log_dict[f"val/class_{i}/Precision"] = precision_metric

                    class_scores.append(roc_auc)

                wandb.log(log_dict, step=cnt)

                # ----------------------------
                # 🎯 CHOOSE OPTIMIZATION TARGET
                # ----------------------------

                # Example: optimize MI class (class 3) AUPRC
                objective_score = class_scores[3]
                print(f"AUROC in epoch={epoch} = ", objective_score.round(3))

                trial.report(objective_score, cnt)
                cnt += 1

                if trial.should_prune():
                    wandb.run.summary["status"] = "pruned"
                    raise optuna.exceptions.TrialPruned()

                if objective_score > best_auroc:
                    best_auroc = objective_score

        wandb.run.summary["best_auroc"] = best_auroc
        wandb.run.summary["status"] = "completed"
        return best_auroc

    finally:
        if hook_handle is not None:
            hook_handle.remove()
        wandb.finish()
        torch.cuda.empty_cache()
        gc.collect()


# -----------------------------
def get_parser():
    parser = argparse.ArgumentParser()
    parser.add_argument('-l', '--train_labels', type=str, required=True)
    parser.add_argument('-c', '--cv_files', type=str, required=True)
    return parser


# -----------------------------
if __name__ == "__main__":

    args = get_parser().parse_args(sys.argv[1:])

    study = optuna.create_study(
        #study_name="ecg_ordinal_optuna",
        study_name="ecg_ordinal_optuna_contrastive",
        direction="maximize",
        storage="sqlite:///ecg_ordinal_optuna_contrastive.db",
        load_if_exists=True,
        pruner=optuna.pruners.NopPruner()
    )


    study.optimize(objective, n_trials=50)

    with wandb.init(
        project=WANDB_PROJECT,
        name="optuna_summary",
        group="optuna_coral",
        tags=["optuna", "summary"],
        reinit=True,
    ):
        wandb.run.summary["best_auroc"] = study.best_value
        wandb.run.summary["best_params"] = study.best_params

    print("\n====================")
    print("BEST TRIAL")
    print("====================")
    print("Best AUROC:", study.best_value)
    print("Best Params:", study.best_params)
