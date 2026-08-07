import argparse
import sys
import os
import warnings
import random
from collections import Counter

os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'

import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from tqdm import tqdm
import psutil

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    roc_auc_score,
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
    confusion_matrix,
    balanced_accuracy_score,
    roc_curve,
    auc,
    precision_recall_curve,
    ConfusionMatrixDisplay,
)
from sklearn.preprocessing import label_binarize

import wandb
from coral_pytorch.losses import coral_loss
from coral_pytorch.dataset import proba_to_label, label_to_levels, levels_from_labelbatch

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
    CoralFocalLoss,
)
from src.models.foundation_model import (
    ft_12lead_ECGFounder,
    ft_12lead_ECGFounder_ordinal,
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
    plot_heatmap_cm,
)

SEED = 1
np.random.seed(SEED)
random.seed(SEED)
torch.manual_seed(SEED)
torch.cuda.manual_seed(SEED)


def unfreeze_by_keywords(model, keywords):
    for param in model.parameters():
        param.requires_grad = False

    for param in model.dense.parameters():
        param.requires_grad = True

    for name, param in model.named_parameters():
        if any(k in name for k in keywords):
            param.requires_grad = True


def print_trainable_params(model):
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"\nTotal parameters: {total_params:,}")
    print(f"Trainable parameters: {trainable_params:,} ({100 * trainable_params / total_params:.2f}%)")


def log_confusion_matrix(all_labels, all_preds, fold_idx, epoch=None):
    cm = confusion_matrix(all_labels, all_preds)
    fig, ax = plt.subplots(figsize=(5, 5))
    sns.heatmap(
        cm, annot=True, fmt=".2f", cmap="Blues",
        xticklabels=[f"Class {i}" for i in range(cm.shape[0])],
        yticklabels=[f"Class {i}" for i in range(cm.shape[0])],
        ax=ax,
    )
    ax.set_xlabel("Predicted label")
    ax.set_ylabel("True label")
    ax.set_title(f"Fold {fold_idx} Confusion Matrix (Epoch {epoch})")
    plt.tight_layout()
    wandb.log({
        f"confusion_matrices/fold_{fold_idx}/data": {"epoch": epoch, "matrix": cm.tolist()},
        f"confusion_matrices/fold_{fold_idx}/image": wandb.Image(fig),
    })
    plt.close(fig)


def coral_probs(logits):
    """Convert CORAL logits to class probabilities via cumulative link differences."""
    sig = torch.sigmoid(logits)
    ones = torch.ones_like(sig[:, :1])
    zeros = torch.zeros_like(sig[:, :1])
    return torch.cat([ones, sig], dim=1) - torch.cat([sig, zeros], dim=1)


def save_checkpoint(state, path):
    filename = f"checkpoint_{state['step']}_{state['val_auroc']:.4f}.pth"
    torch.save(state, os.path.join(path, filename))


def run_eval(model, loader, device):
    """Run inference and return (all_preds tensor, all_labels tensor)."""
    model.eval()
    all_preds, all_labels = [], []
    with torch.no_grad(), torch.amp.autocast(device_type='cuda'):
        for batch in tqdm(loader, desc="Eval", leave=True):
            input_x, input_y = tuple(t.to(device) for t in batch)
            input_y = input_y.squeeze(-1)
            logits = model(input_x)
            all_preds.append(coral_probs(logits).cpu())
            all_labels.append(input_y.cpu())
    return torch.cat(all_preds), torch.cat(all_labels)


def log_per_class_metrics(all_preds_np, all_labels_bin, prefix="val"):
    """Log per-class ROC/PRC AUC and return (y_pred_class, y_true_class, macro_auroc)."""
    num_classes = all_labels_bin.shape[1]
    y_pred_class = np.argmax(all_preds_np, axis=1)
    y_true_class = np.argmax(all_labels_bin, axis=1)
    roc_aucs = []

    for i in range(num_classes):
        fpr, tpr, _ = roc_curve(all_labels_bin[:, i], all_preds_np[:, i])
        roc_auc = auc(fpr, tpr)
        precision_vals, recall_vals, _ = precision_recall_curve(all_labels_bin[:, i], all_preds_np[:, i])
        prc_auc = auc(recall_vals, precision_vals)
        roc_aucs.append(roc_auc)
        print(f"Class {i} ROC AUC: {roc_auc:.3f}, PRC AUC: {prc_auc:.3f}")
        wandb.log({f"{prefix}_AUROC_class{i}": roc_auc, f"{prefix}_AUPRC_class{i}": prc_auc})

    macro_auroc = float(np.mean(roc_aucs))
    print(f"Macro AUROC: {macro_auroc:.3f}")
    wandb.log({f"{prefix}_macro_AUROC": macro_auroc})
    return y_pred_class, y_true_class, macro_auroc


def get_parser():
    parser = argparse.ArgumentParser(description='Train model(s).')
    parser.add_argument('-l', '--train_labels', type=str, required=True)
    parser.add_argument('-t', '--test_labels', type=str, required=True)
    parser.add_argument('-c', '--cv_files', type=str, required=True)
    parser.add_argument('-d', '--data_folder', type=str, required=True)
    return parser


def run(args):
    print("Free mem: ", psutil.virtual_memory())

    BATCH_SIZE = 32
    LEARNING_RATE = 1e-3
    RMV_BLW = True
    STD_SCALE = False
    LOW_PASS = True
    NOTCH_FILTER = True
    MINMAX_SCALE = False
    FS = 500
    NUM_CLASSES = 4
    TASK = "task4"
    ALPHA = [0.30, 0.88, 0.65]
    GAMMA = [0.23, 1.48, 0.08]
    IMPORTANCE = [0.77, 0.06, 0.92]
    ECG_SAMPLE_PLOT = 102
    DATASET_DATE = "2026-02-16"

    wandb.init(
        project="AIECG-MI",
        config={
            "Batch size": BATCH_SIZE,
            "Learning rate": LEARNING_RATE,
            "Remove baseline wander": RMV_BLW,
            "Notch filter": NOTCH_FILTER,
            "Lowpass filter": LOW_PASS,
            "MinMaxScaling": MINMAX_SCALE,
            "Sampling frequency": FS,
            "Dataset date": DATASET_DATE,
            "Task": TASK,
            "Loss": "CoralOrdinalFocalLoss",
            "Gamma": GAMMA,
            "Alpha": ALPHA,
            "Test_data": True,
        },
    )

    df_train = read_label_file(args.train_labels)
    df_test = read_label_file(args.test_labels)

    train_name = "train_ecgs_all"
    test_name = "test_ecgs"
    train_path = f"./data/processed/{train_name}_{FS}hz.npy"
    test_path = f"./data/processed/{test_name}_{FS}hz.npy"

    _ = load_ecg(args.data_folder, df_train["jobID"], FS, name=train_name)
    _ = load_ecg(args.data_folder, df_test["jobID"], FS, name=test_name)

    jobid_train = np.asarray(df_train["jobID"])
    jobid_test = np.asarray(df_test["jobID"])

    print(f"Train job IDs: {jobid_train.shape[0]} total, {len(np.unique(jobid_train))} unique")
    print(f"Test  job IDs: {jobid_test.shape[0]} total, {len(np.unique(jobid_test))} unique")

    X_train = np.load(train_path)
    X_test = np.load(test_path)

    print(f"ECGs before exclusions — train: {X_train.shape[0]}, test: {X_test.shape[0]}")

    X_train, jobid_train, df_train = inclusion_exclusion_new(X_train, jobid_train, df_train, TASK)
    X_test, jobid_test, df_test = inclusion_exclusion_new(X_test, jobid_test, df_test, TASK)

    print(f"ECGs after exclusions  — train: {X_train.shape[0]}, test: {X_test.shape[0]}")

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
        print("Applying low-pass filter..")
        X_train = lowpass_filter(X_train)
        X_test = lowpass_filter(X_test)
        plot_12_lead_ecg(X_train[ECG_SAMPLE_PLOT], sampling_rate=FS, description="lowpass_filter")

    if STD_SCALE:
        print("Applying standard scaler..")
        X_train = scale_pr_patient_pr_lead(X_train)
        X_test = scale_pr_patient_pr_lead(X_test)
        plot_12_lead_ecg(X_train[ECG_SAMPLE_PLOT], sampling_rate=FS, description="std_scale")

    if MINMAX_SCALE:
        print("Applying MinMax scaler..")
        X_train = minmax_scale_pr_patient_pr_lead(X_train)
        X_test = minmax_scale_pr_patient_pr_lead(X_test)
        plot_12_lead_ecg(X_train[ECG_SAMPLE_PLOT], sampling_rate=FS, description="minmax_scale")

    y_train = preprocess_labels(df_train["label"], TASK)
    y_test = preprocess_labels(df_test["label"], TASK)

    y_test_info = df_test[["checked_bangin", "Indikasjon"]].reset_index()
    print(f"y_test_info shape: {y_test_info.shape}")

    print(f"Train class distribution: {np.unique(y_train, return_counts=True)}")
    print(f"Test  class distribution: {np.unique(y_test, return_counts=True)}")

    y_train = np.expand_dims(np.asarray(y_train), 1)
    y_test = np.expand_dims(np.asarray(y_test), 1)
    print(f"y_train shape: {y_train.shape}")

    device = torch.device('cuda:0')
    os.makedirs('./eval/', exist_ok=True)

    model = ft_12lead_ECGFounder_ordinal(device, './12_lead_ECGFounder.pth', NUM_CLASSES, linear_prob=True)

    trainloader = DataLoader(ECGDataset(X_train, y_train), batch_size=BATCH_SIZE, shuffle=True, num_workers=0)
    testloader = DataLoader(ECGDataset(X_test, y_test), batch_size=BATCH_SIZE, shuffle=False, num_workers=0)

    print(f"\n########## n_classes: {NUM_CLASSES} ##########")

    criterion = CoralFocalLoss(
        gamma=GAMMA,
        alpha=ALPHA,
        importance_weights=torch.tensor(IMPORTANCE),
    )

    epochs_schedule = [
        (2, []),                    # Stage 1: only CoralLayer
        (2, ["conv3", "conv2"]),    # Stage 2: last conv layers
        (2, ["se_fc1", "se_fc2"]),  # Stage 3: SE block
        (2, "all"),                 # Stage 4: full fine-tune
    ]
    # Stage 1 uses 1e-3 (not 1e-2) — head-only training needs a smaller LR
    lr_schedule = [1e-3, 1e-3, 1e-4, 1e-5]
    GRAD_CLIP = 1.0

    scaler = torch.amp.GradScaler()
    best_val_auroc = 0.0
    best_ckpt_path = './eval/best_model.pth'
    eval_steps = len(trainloader)
    step = 0
    last_epoch = 0

    for stage, (n_epochs, keywords) in enumerate(epochs_schedule):
        if keywords == "all":
            for param in model.parameters():
                param.requires_grad = True
        else:
            unfreeze_by_keywords(model, keywords)

        optimizer = AdamMuon(model.parameters(), lr=lr_schedule[stage])
        total_steps = n_epochs * len(trainloader)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=total_steps, eta_min=lr_schedule[stage] / 10)
        print(f"\n--- Stage {stage + 1}: lr={lr_schedule[stage]} ---")
        print_trainable_params(model)

        for epoch in range(n_epochs):
            last_epoch = epoch
            model.train()
            for batch in tqdm(trainloader, desc='Training'):
                input_x, input_y = tuple(t.to(device) for t in batch)

                # On-the-fly ECG augmentation (numpy → augment → back to tensor)
                input_x_np = input_x.cpu().numpy()
                input_x_np = augment_ecg_batch(input_x_np)
                input_x = torch.tensor(input_x_np, dtype=torch.float32).to(device)

                input_y = input_y.squeeze(-1).int()
                optimizer.zero_grad()

                with torch.amp.autocast(device_type='cuda'):
                    outputs = model(input_x)
                    levels = levels_from_labelbatch(input_y, NUM_CLASSES).to(outputs.device)
                    loss = criterion(outputs, levels)

                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
                scaler.step(optimizer)
                scaler.update()
                scheduler.step()
                step += 1

                if step % eval_steps == 0:
                    print(f'Epoch {epoch} step {step}  lr={scheduler.get_last_lr()[0]:.2e}')
                    all_preds, all_labels = run_eval(model, testloader, device)
                    all_labels_bin = label_binarize(all_labels.numpy(), classes=list(range(NUM_CLASSES)))
                    _, _, macro_auroc = log_per_class_metrics(all_preds.numpy(), all_labels_bin, prefix="val_epoch_history")

                    if macro_auroc > best_val_auroc:
                        best_val_auroc = macro_auroc
                        torch.save(model.state_dict(), best_ckpt_path)
                        print(f"  → New best macro AUROC {best_val_auroc:.4f}, checkpoint saved.")

                    model.train()

    # Load best checkpoint for final evaluation
    print(f"\nLoading best model (macro AUROC {best_val_auroc:.4f}) for final evaluation.")
    model.load_state_dict(torch.load(best_ckpt_path))

    # Final evaluation
    all_preds, all_labels = run_eval(model, testloader, device)
    all_preds_np = all_preds.numpy()
    all_labels_bin = label_binarize(all_labels.numpy(), classes=list(range(NUM_CLASSES)))

    pred_df = pd.DataFrame(all_preds_np, columns=[f'prob_class_{i}' for i in range(NUM_CLASSES)])
    pred_df['predicted_class'] = np.argmax(all_preds_np, axis=1)
    pred_df['jobID'] = jobid_test

    df_test = df_test.merge(pred_df, on='jobID', how='left')
    out_csv = './reports/test_results/final_dataset/test_results_ordinal_focal_foundation_model.csv'
    os.makedirs(os.path.dirname(out_csv), exist_ok=True)
    df_test.to_csv(out_csv, index=False)
    print(f"Saved merged predictions to {out_csv}")

    y_pred_class, y_true_class, _ = log_per_class_metrics(all_preds_np, all_labels_bin, prefix="Final_val")

    for i in range(NUM_CLASSES):
        y_true_bin = (y_true_class == i)
        y_pred_bin = (y_pred_class == i)
        tn, fp, fn, tp = confusion_matrix(y_true_bin, y_pred_bin).ravel()
        sensitivity = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        specificity = tn / (tn + fp) if (tn + fp) > 0 else 0.0
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        print(f"Class {i} — Sensitivity: {sensitivity:.3f}, Specificity: {specificity:.3f}, Precision: {prec:.3f}")
        wandb.log({
            f"Final_val_Sensitivity_class{i}": sensitivity,
            f"Final_val_Specificity_class{i}": specificity,
            f"Final_val_Precision_class{i}": prec,
        })

        if i == 3:
            try:
                print("\n=== STEMI / NSTEMI subgroup evaluation (class 3) ===")
                gt3 = all_labels_bin[:, 3]
                prob3 = all_preds_np[:, 3]

                indices_stemi = y_test_info.index[y_test_info["Indikasjon"].isin(["STEMI", "ingen"])].tolist()
                indices_nstemi = y_test_info.index[y_test_info["Indikasjon"].isin(["NSTEMI", "UAP", "ingen"])].tolist()

                if indices_stemi:
                    roc_auc_stemi = auc(*roc_curve(gt3[indices_stemi], prob3[indices_stemi])[:2])
                    prc_stemi = average_precision_score(gt3[indices_stemi], prob3[indices_stemi])
                    print(f"STEMI  ROC-AUC: {roc_auc_stemi:.3f}, PRC-AUC: {prc_stemi:.3f}")
                    wandb.log({"Final_val_ROC_stemi": roc_auc_stemi, "Final_val_PRC_stemi": prc_stemi})

                if indices_nstemi:
                    roc_auc_nstemi = auc(*roc_curve(gt3[indices_nstemi], prob3[indices_nstemi])[:2])
                    prc_nstemi = average_precision_score(gt3[indices_nstemi], prob3[indices_nstemi])
                    print(f"NSTEMI ROC-AUC: {roc_auc_nstemi:.3f}, PRC-AUC: {prc_nstemi:.3f}")
                    wandb.log({"Final_val_ROC_nstemi": roc_auc_nstemi, "Final_val_PRC_nstemi": prc_nstemi})

            except Exception as e:
                warnings.warn(f"Failed to compute STEMI/NSTEMI subgroup metrics: {e}")

    log_confusion_matrix(y_true_class, y_pred_class, fold_idx=0, epoch=last_epoch)
    wandb.finish()


if __name__ == '__main__':
    run(get_parser().parse_args(sys.argv[1:]))
