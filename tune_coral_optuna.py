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

    # Sample hyperparameters before wandb.init so they can be passed as config
    #gamma = [
    #    trial.suggest_float(f"gamma_{i}", 0.0, 2.0)
    #    for i in range(N_CLASSES - 1)
    #]
    #alpha = [
    #    trial.suggest_float(f"aplha_{i}", 0.0, 1.0)
    #    for i in range(N_CLASSES - 1)
    #]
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

    wandb.init(
        project=WANDB_PROJECT,
        name=f"ordinal_trial_{trial.number}",
        group="optuna_coral",
        tags=["optuna", "coral", "bayesian"],
        config={
            "task": TASK,
            "trial_number": trial.number,
            #"gamma": gamma,
            #"alpha": alpha,
            "class_weights": class_weights,
            "initial_lr": initial_lr,
            "rmv_blw": rmv_blw,
            "notch_filter": notch,
            "low_pass": low_pass,
            "minmax_scale": minmax_scale,
            "epoch_1" : epoch_1,
            "epoch_2" : epoch_2,
            "epoch_3" : epoch_3,
            "epoch_4" : epoch_4,
        },
        reinit=True,
    )

    try:

        # ---- Load data ----
        X_train, y_train, X_val, y_val = load_single_fold(args, rmv_blw, notch, low_pass, minmax_scale)

        # ---- Build model ----
        model = ft_12lead_ECGFounder_ordinal(
            DEVICE, MODEL_PATH, n_classes=N_CLASSES, linear_prob=True
        ).to(DEVICE)

        train_dataset = ECGDataset(X_train, y_train)
        val_dataset = ECGDataset(X_val, y_val)

        trainloader = torch.utils.data.DataLoader(
            train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=0
        )
        valloader = torch.utils.data.DataLoader(
            val_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=0
        )
        criterion = CoralCriterion(importance_weights=torch.tensor(class_weights))
        #criterion = CoralFocalLoss(
        #    gamma=gamma,
        #    alpha=alpha,
        #    importance_weights=torch.tensor(class_weights)
        #)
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
        print("Parameters:")
        #print("Alpha:")
        #print(str(alpha))
        #print("Gamma:")
        #print(str(gamma))
        print("class weights:")
        print(str(class_weights))
        for stage, (n_epochs, keywords) in enumerate(epochs_schedule):
            if keywords == "all":
                for param in model.parameters():
                    param.requires_grad = True
            else:
                unfreeze_by_keywords(model, keywords)

            optimizer = AdamMuon(model.parameters(), lr=lr_schedule[stage])
            print(f"\n--- Stage {stage+1}: Unfreezing last blocks, lr={lr_schedule[stage]} ---")
            print_trainable_params(model)


            # ---- Training Loop ----
            for epoch in range(n_epochs):

                model.train()
                for batch in trainloader:
                    x, y = tuple(t.to(DEVICE) for t in batch)
                    y = y.squeeze(-1).int()

                    logits = model(x)
                    levels = levels_from_labelbatch(y, N_CLASSES).to(logits.device)

                    loss = criterion(logits, levels)

                    optimizer.zero_grad()
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                    optimizer.step()

                # ---- Validation ----
                model.eval()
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
        study_name="ecg_ordinal_optuna_new",
        direction="maximize",
        storage="sqlite:///ecg_ordinal_optuna_new.db",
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