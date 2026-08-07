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
import pandas as pd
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

import tensorflow as tf
from tensorflow.keras.models import Model

from sklearn.model_selection import train_test_split
from sklearn.utils import resample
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

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler

from src.models.utils import get_best_hyperparameters
from src.models.model import (
    build_inception_model,
    build_convNeXt_model,
    build_xresnet101,
)
from src.models.model_new import *
from src.models.optimizers import *
from src.models.foundation_model import (
    ft_12lead_ECGFounder,
    binary_eval_with_dynamic_thresh,
    evaluate_model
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
)
from src.data.labels.metrics import compute_metrics
from src.visualization.visualize import (
    plot_12_lead_ecg,
    plot_roc,
    plot_pr,
    plot_confusion_matrix,
    plot_heatmap_cm
)
SEED = 1
np.random.seed(SEED)
random.seed(SEED)
torch.manual_seed(SEED)
torch.cuda.manual_seed(SEED)

import wandb

os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'  # Suppress TF warnings

def log_confusion_matrix(all_labels, all_preds, fold_idx, epoch=None):
    cm = confusion_matrix(all_labels, all_preds)

    fig, ax = plt.subplots(figsize=(5,5))
    sns.heatmap(cm, annot=True, fmt=".2f", cmap="Blues",
                xticklabels=[f"Class {i}" for i in range(cm.shape[0])],
                yticklabels=[f"Class {i}" for i in range(cm.shape[0])],
                ax=ax)
    ax.set_xlabel("Predicted label")
    ax.set_ylabel("True label")
    ax.set_title(f"Fold {fold_idx} Confusion Matrix (Epoch {epoch})")
    plt.tight_layout()
    wandb.log({f"confusion_matrix/fold_{fold_idx}": wandb.Image(fig), "epoch": epoch})
    plt.close(fig)

def make_balanced_sampler(labels):
    """WeightedRandomSampler giving each class equal expected frequency per batch."""
    labels = np.asarray(labels).flatten()
    classes, counts = np.unique(labels, return_counts=True)
    weight_per_class = 1.0 / counts
    sample_weights = np.array([weight_per_class[np.searchsorted(classes, l)] for l in labels])
    return WeightedRandomSampler(
        weights=torch.DoubleTensor(sample_weights),
        num_samples=len(sample_weights),
        replacement=True,
    )


def save_checkpoint(state, path):
    filename = 'checkpoint_{0}_{1:.4f}.pth'.format(state['step'], state['val_auroc'])
    filename = os.path.join(path, filename)
    torch.save(state, filename)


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
    for _, param in model.named_parameters():
        num_params = param.numel()
        total_params += num_params
        if param.requires_grad:
            trainable_params += num_params

    
    print(f"\nTotal parameters: {total_params:,}")
    print(f"Trainable parameters: {trainable_params:,} ({100*trainable_params/total_params:.2f}%)")


# Parse arguments.
def get_parser():
    description = 'Train model(s).'
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument('-l', '--train_labels', type=str, required=True)
    parser.add_argument('-t', '--test_labels', type=str, required=True)
    parser.add_argument('-c', '--cv_files', type=str, required=True)
    parser.add_argument('-d', '--data_folder', type=str, required=True)
    return parser

# Run the code.
def run(args):

    print("Free mem: ", psutil.virtual_memory())
    EPOCHS = 2
    BATCH_SIZE = 32
    LEARNING_RATE = 1e-3
    RMV_BLW = True
    STD_SCALE = False
    NOTCH_FILTER = True
    LOW_PASS = True
    MINMAX_SCALE = False
    FS = 500
    TIME = 10
    ECG_LEN = int(FS * 10)
    TASK = "task6"
    ECG_SAMPLE_PLOT = 102
    DATASET_DATE = "2026-02-16"


    params = {
        "Epochs": EPOCHS, "Batch size": BATCH_SIZE, "Learning rate": LEARNING_RATE,
        "Remove baseline wander": RMV_BLW, "Notch filter": NOTCH_FILTER,
        "Lowpass filter": LOW_PASS, "MinMaxScaling": MINMAX_SCALE,
        "Sampling frequency": FS, "Dataset date": DATASET_DATE, "Task": TASK,
    }
    loss_params = {
        "Loss": "BCEWithLogitsLoss",
        "Sampling": "balanced",
    }
    wandb.init(
        project="AIECG-MI",
        config={**params, **{f"loss_{k}": v for k, v in loss_params.items()}, "Test_data": True}
    )

    df_train = read_label_file(args.train_labels)
    df_test = read_label_file(args.test_labels)

    train_name = "train_ecgs_all"
    test_name = "test_ecgs"

    train_path = "./data/processed/" + train_name + "_" + str(FS) + "hz.npy"
    test_path = "./data/processed/" + test_name + "_" + str(FS) + "hz.npy"

    _ = load_ecg(args.data_folder, df_train["jobID"], FS, name=train_name)
    _ = load_ecg(args.data_folder, df_test["jobID"], FS, name=test_name)

    jobid_train = df_train["jobID"]
    jobid_test = df_test["jobID"]

    print("lenght job id (train): ", jobid_train.shape[0])
    print("lenght unique job id (train): ", jobid_train.nunique())

    print("lenght job id (test): ", jobid_test.shape[0])
    print("lenght unique job id (test): ", jobid_test.nunique())

    jobid_train = np.asarray(jobid_train)
    jobid_test = np.asarray(jobid_test)

    X_train = np.load(train_path)
    X_test = np.load(test_path)

    print(f"Total number of ECGs in train set: {X_train.shape[0]}")
    print(f"Total number of ECGs in val set: {X_test.shape[0]}")

    X_train, jobid_train, df_train = inclusion_exclusion_new(X_train, jobid_train, df_train, TASK)
    X_test, jobid_test, df_test = inclusion_exclusion_new(X_test, jobid_test, df_test, TASK)


    print(f"Total number of ECGs in train set (after exclusions): {X_train.shape[0]}")
    print(f"Total number of ECGs in val set (after exclusions): {X_test.shape[0]}")
    #print(f"Total number of ECGs in test set (after exclusions): {X_test.shape[0]}")

    #plot_12_lead_ecg(X_train[ECG_SAMPLE_PLOT,:,:], sampling_rate=FS, description="before_preprocessing")

    if RMV_BLW == True:
        print("Removing baseline wander..")
        X_train = remove_baseline_wander(X_train, fs = FS)
        X_test = remove_baseline_wander(X_test, fs = FS)
        plot_12_lead_ecg(X_train[ECG_SAMPLE_PLOT,:,:], sampling_rate=FS, description="baseline_removal")

    if NOTCH_FILTER == True:
        print("Applying notch filter..")
        X_train = notch_filter(X_train)
        X_test = notch_filter(X_test)
        plot_12_lead_ecg(X_train[ECG_SAMPLE_PLOT,:,:], sampling_rate=FS, description="notch_filter")

    if LOW_PASS == True:
        print("Applying low pass filter..")
        #X_train = safe_lowpass_filter(X_train)
        X_train = lowpass_filter(X_train)
        #X_test = safe_lowpass_filter(X_test)
        X_test = lowpass_filter(X_test)
        plot_12_lead_ecg(X_train[ECG_SAMPLE_PLOT,:,:], sampling_rate=FS, description="lowpass_filter")

    if STD_SCALE == True:
        print("Applying standard scaler..")
        X_train = scale_pr_patient_pr_lead(X_train)
        X_test = scale_pr_patient_pr_lead(X_test)
        #X_train, X_test = scale_signals(X_train, X_test, "./models/scaler/" + model_str)
        plot_12_lead_ecg(X_train[ECG_SAMPLE_PLOT,:,:], sampling_rate=FS, description="std_scale")

    if MINMAX_SCALE == True:
        print("Applying MinMax scaler..")
        X_train = minmax_scale_pr_patient_pr_lead(X_train)
        X_test = minmax_scale_pr_patient_pr_lead(X_test)
        #X_train, X_test = scale_signals(X_train, X_test, "./models/scaler/" + model_str)
        plot_12_lead_ecg(X_train[ECG_SAMPLE_PLOT,:,:], sampling_rate=FS, description="minmax_scale")



    y_train = df_train["label"]
    y_test = df_test["label"]
    y_test_unprocessed_labels = y_test.copy()
    y_test_unprocessed_labels = y_test_unprocessed_labels.reset_index()

    y_test_info = df_test[["checked_bangin","Indikasjon"]].reset_index()
    print("y_test_info:", y_test_info.shape)
    #y_test = df_test["label"]

    y_train = preprocess_labels(y_train, TASK)
    y_test = preprocess_labels(y_test, TASK)
    #y_test = preprocess_labels(y_test, TASK)
    #plot_12_lead_ecg(X_train[ECG_SAMPLE_PLOT,:,:], sampling_rate=FS, description="signal_quality_check")

    #X_train, y_train = exclude_flat_ecgs(X_train, y_train)
    #X_test, y_test = exclude_flat_ecgs(X_test, y_test)


    if (TASK == "task5"):
        y_train = tf.keras.utils.to_categorical(y_train)
        y_test = tf.keras.utils.to_categorical(y_test)


    print(X_train.shape)
    print(y_train.shape)

    print("Klasser trening :",np.unique(y_train, return_counts=True))
    print("Klasser test :",np.unique(y_test, return_counts=True))

    y_train = np.asarray(y_train)
    y_test  = np.asarray(y_test)
    y_train = np.expand_dims(y_train, 1)
    y_test  = np.expand_dims(y_test,  1)
    n_classes = y_train.shape[1]

    early_stop_lr = 1e-6
    #GRAD_CLIP = 1.0
    USE_AMP = False
    STAGE_PATIENCE = 1
    device = torch.device('cuda:0')

    saved_dir = './eval/'
    os.makedirs('./eval/', exist_ok=True)


    pth = './12_lead_ECGFounder.pth'
    model = ft_12lead_ECGFounder(device, pth, n_classes, linear_prob=True)


    train_dataset = ECGDataset(X_train, y_train)
    trainloader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        sampler=make_balanced_sampler(y_train),
        num_workers=0,
    )

    test_dataset = ECGDataset(X_test, y_test)
    testloader = DataLoader(
        test_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0  # 🔥 Important to avoid fork + JAX issue
    )

    criterion = nn.BCEWithLogitsLoss()
    epochs_schedule = [
        (4,  []),                    # Stage 1: only CoralLayer
        (4,  ["conv3", "conv2"]),    # Stage 2: last conv layers
        (4,  ["se_fc1", "se_fc2"]),  # Stage 3: SE block
        (4, "all"),                 # Stage 4: full fine-tune
    ]
    lr_schedule = [1e-2, 1e-3, 1e-4, 1e-5]
    wd_schedule = [1e-4, 2e-4, 5e-4, 1e-3]
    scaler = torch.cuda.amp.GradScaler(enabled=USE_AMP)

    ### train model
    best_val_auroc = 0.
    best_ckpt_path = None
    step = 0
    current_lr = LEARNING_RATE
    all_res = []
    total_steps_per_epoch = len(trainloader)
    eval_steps = total_steps_per_epoch


    for stage, (n_epochs, keywords) in enumerate(epochs_schedule):
        if keywords == "all":
            for param in model.parameters():
                param.requires_grad = True
        else:
            unfreeze_by_keywords(model, keywords)

        if stage > 0 and best_ckpt_path is not None:
            chk = torch.load(best_ckpt_path, map_location=device)
            model.load_state_dict(chk["state_dict"])
            model.to(device)

        optimizer = AdamMuon(model.parameters(), lr=lr_schedule[stage], weight_decay=wd_schedule[stage])
        lr_scheduler = torch.optim.lr_scheduler.OneCycleLR(
            optimizer,
            max_lr=lr_schedule[stage],
            steps_per_epoch=total_steps_per_epoch,
            epochs=n_epochs,
            pct_start=0.1,
            anneal_strategy='cos',
            div_factor=10.0,
            final_div_factor=100.0,
        )
        print(f"\n--- Stage {stage+1}: Unfreezing last blocks, lr={lr_schedule[stage]} ---")
        print_trainable_params(model)

        stage_best_auroc = 0.
        stage_no_improve = 0
        stage_early_stop = False
        for epoch in range(n_epochs):
            if stage_early_stop:
                break
            ### train
            for batch in tqdm(trainloader,desc='Training'):
                input_x, input_y = tuple(t.to(device) for t in batch)
                input_y = input_y.squeeze(-1)  # My fix
                optimizer.zero_grad()
                with torch.cuda.amp.autocast(enabled=USE_AMP):
                    outputs = model(input_x)
                    loss = criterion(outputs, input_y)
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                #torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
                scaler.step(optimizer)
                scaler.update()
                lr_scheduler.step()
                step += 1
                wandb.log({"lr": lr_scheduler.get_last_lr()[0]}, step=step)

                if step % eval_steps == 0:
                    print('Epoch {} step {}'.format(epoch, step))
                    all_gt, all_pred_prob = evaluate_model(model, testloader, device, eval_name="Test")
                    print(all_gt)
                    print(all_pred_prob)
                    #time.sleep(100)
                    #all_gt_test, all_pred_prob_test = evaluate_model(model, testloader, device, eval_name="Test")
                    res, val_auroc, res_sens, res_spec, res_f1, val_auprc,val_ppv, thre = binary_eval_with_dynamic_thresh(
                        all_gt, all_pred_prob
                    )
                    wandb.log({"val_AUROC_epoch_history": val_auroc, "val_AUPRC_epoch_history": val_auprc}, step=step)
                    ### save model and res
                    is_best = bool(val_auroc > best_val_auroc)
                    if is_best:
                        best_val_auroc = val_auroc
                        print('==> Saving a new val best!')
                        save_checkpoint({
                            'epoch': epoch,
                            'step': step,
                            'state_dict': model.state_dict(),
                            'optimizer': optimizer.state_dict(),
                            'val_auroc': float(val_auroc) if val_auroc is not None else 0.0,
                        }, saved_dir)
                        best_ckpt_path = os.path.join(
                            saved_dir,
                            'checkpoint_{0}_{1:.4f}.pth'.format(step, float(val_auroc))
                        )

                    if val_auroc > stage_best_auroc:
                        stage_best_auroc = val_auroc
                        stage_no_improve = 0
                    else:
                        stage_no_improve += 1
                        if stage_no_improve >= STAGE_PATIENCE:
                            print(f"Stage {stage+1} early stop at epoch {epoch} (no improvement for {STAGE_PATIENCE} evals)")
                            stage_early_stop = True
                            break

                    model.train()

        # === Reload best model before final evaluation ===
    best_checkpoint = None
    for f in os.listdir(saved_dir):
        if f.startswith("checkpoint_") and f.endswith(".pth"):
            best_checkpoint = os.path.join(saved_dir, f)
    if best_checkpoint is None:
        raise FileNotFoundError("No checkpoint found in ./eval/")

    print(f"Loading best model weights from {best_checkpoint}")
    checkpoint = torch.load(best_checkpoint, map_location=device)
    model.load_state_dict(checkpoint["state_dict"])
    model.to(device)
    model.eval()

    all_gt, all_pred_prob = evaluate_model(model, testloader, device, eval_name="Test")

    # Convert to numpy arrays
    all_gt_np = np.array(all_gt).flatten()
    all_pred_prob_np = np.array(all_pred_prob).flatten()

    if len(all_pred_prob_np) != len(df_test):
        warnings.warn(
            f"Length mismatch in binary preds: {len(all_pred_prob_np)} vs df_test: {len(df_test)}"
        )

    df_test["binary_true"] = all_gt_np[: len(df_test)]
    df_test["binary_prob"] = all_pred_prob_np[: len(df_test)]

    # === Save final CSV ===
    output_path = './reports/test_results/final_dataset/test_results_binary_focal_foundation_model.csv'
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    df_test.to_csv(output_path, index=False)
    print(f"\n✅ Saved all predictions (multiclass + binary) to {output_path}")


    res, val_auroc, res_sens, res_spec, res_f1, val_auprc,val_ppv, thre = binary_eval_with_dynamic_thresh(
        all_gt, all_pred_prob
    )
    wandb.log({
        "Final_val_AUROC_class3": val_auroc,
        "Final_val_AUPRC_class3": val_auprc,
        "Final_val_Sensitivity_class3": res_sens,
        "Final_val_Specificity_class3": res_spec,
        "Final_val_Precision_class3": val_ppv,
        "Final_val_F1_class3": res_f1,
        "Final_val_threshold_class3": thre,
    })

    log_confusion_matrix(all_gt, (all_pred_prob>thre)*1, 0, epoch)


    os.makedirs("./reports/figures/foundation_model/", exist_ok=True)
    """
    roc_auc, roc_path = plot_roc(all_gt, all_pred_prob, TASK, FS)
    ap, pr_path = plot_pr(all_gt, all_pred_prob, TASK, FS)

    cm, cf_path = plot_confusion_matrix(
        all_gt, all_pred_prob, TASK, FS,
        labels=(["Controls/NOMI","OMI"], ["Controls/NOMI","OMI"]),
        title="Confusion Matrix (Threshold=0.5)"
    )
    """
    indices_nstemi = y_test_info.index[(y_test_info["Indikasjon"] == "NSTEMI") | (y_test_info["Indikasjon"] == "UAP") | (y_test_info["Indikasjon"] == "ingen")].tolist()
    indices_stemi = y_test_info.index[(y_test_info["Indikasjon"] == "STEMI") | (y_test_info["Indikasjon"] == "ingen")].tolist()


    fpr_stemi, tpr_stemi, _ = roc_curve(all_gt[indices_stemi], all_pred_prob[indices_stemi])
    roc_auc_stemi = auc(fpr_stemi, tpr_stemi)
    prc_stemi = average_precision_score(all_gt[indices_stemi], all_pred_prob[indices_stemi])
    wandb.log({"Final_val_ROC_stemi": roc_auc_stemi, "Final_val_PRC_stemi": prc_stemi})

    fpr_nstemi, tpr_nstemi, _ = roc_curve(all_gt[indices_nstemi], all_pred_prob[indices_nstemi])
    roc_auc_nstemi = auc(fpr_nstemi, tpr_nstemi)
    prc_nstemi = average_precision_score(all_gt[indices_nstemi], all_pred_prob[indices_nstemi])

    wandb.log({"Final_val_ROC_nstemi": roc_auc_nstemi, "Final_val_PRC_nstemi": prc_nstemi})
    """
    roc_auc_stemi, _ = plot_roc(all_gt[indices_stemi], all_pred_prob[indices_stemi], TASK, FS, "_STEMI")
    ap_stemi, _ = plot_pr(all_gt[indices_stemi], all_pred_prob[indices_stemi], TASK, FS, "_STEMI")

    roc_auc_nstemi, _ = plot_roc(all_gt[indices_nstemi], all_pred_prob[indices_nstemi], TASK, FS, "_NSTEMI")
    ap_nstemi, _ = plot_pr(all_gt[indices_nstemi], all_pred_prob[indices_nstemi], TASK, FS, "_NSTEMI")
    """
    #TODO: 12-lead plot func here:
    #plot_ecg_grid(missed_MI, "./reports/figures/val_mi_missed/", "missed")
    #plot_ecg_grid(correct_MI, "./reports/figures/val_mi_correct/", "correct")
    shutil.rmtree(saved_dir)

    wandb.finish()
    """
    plt.figure(figsize=(6,8))
    sns.heatmap(df_cm, annot=True, cmap="Blues", fmt="d")
    plt.title("4x2 Confusion Matrix")
    plt.ylabel("Actual")
    plt.xlabel("Predicted")
    plt.xticks([0.5,1.5],["Controls/NOMI","OMI"])
    plt.yticks([0.5,1.5,2.5,3.5],["Controls","Current routines","Urgent","Emergency"])
    plt.savefig("./reports/figures/foundation_model/CF_4x2" + TASK +  "_" + str(FS) +".png")


    indices_bangin = np.asarray(y_test_info.index[y_test_info["checked_bangin"] == 1].tolist())

    print("ROC all: ",roc_auc_score(all_gt,all_pred_prob))

    print("ROC checked by bangin: ",roc_auc_score(all_gt[indices_bangin],all_pred_prob[indices_bangin]))

    indices_checked_bangin = np.asarray(y_test_info.index[(y_test_info["checked_bangin"] == 1) | (y_test_info["Indikasjon"] == "ingen")].tolist())

    print("ROC checked by bangin: ",roc_auc_score(all_gt[indices_checked_bangin],all_pred_prob[indices_checked_bangin]))

    cm_42 = confusion_matrix(y_val_unprocessed_labels[indices_checked_bangin], y_pred[indices_checked_bangin])

    df_cm = pd.DataFrame(
        cm_42[:,:2],
        index=["actual_0","actual_1","actual_2","actual_3"],
        columns=["pred_0","pred_1"]

    )


    plt.figure(figsize=(6,8))
    sns.heatmap(df_cm, annot=True, cmap="Blues", fmt="d")
    plt.title("4x2 Confusion Matrix Checked by Bangin")
    plt.ylabel("Actual")
    plt.xlabel("Predicted")
    plt.xticks([0.5,1.5],["Controls/NOMI","OMI"])
    plt.yticks([0.5,1.5,2.5,3.5],["Controls","Current routines","Urgent","Emergency"])
    plt.savefig("./reports/figures/foundation_model/CF_4x2" + TASK +  "_" + str(FS) +"_checked_bangin.png")



    #print("indices_stemi:", indices_stemi)

    y_pred = (all_pred_prob >= 0.5).astype(int)
    #print("stemi ind GT", y_val_unprocessed_labels[indices_stemi])
    #print("stemi ind prob", y_pred[indices_stemi])

    cm_42 = confusion_matrix(y_val_unprocessed_labels[indices_stemi], y_pred[indices_stemi])
    df_cm = pd.DataFrame(
        cm_42[:,:2],
        index=["actual_0","actual_1","actual_2","actual_3"],
        columns=["pred_0","pred_1"]

    )


    plt.figure(figsize=(6,8))
    sns.heatmap(df_cm, annot=True, cmap="Blues", fmt="d")
    plt.title("4x2 Confusion Matrix STEMI")
    plt.ylabel("Actual")
    plt.xlabel("Predicted")
    plt.xticks([0.5,1.5],["Controls/NOMI","OMI"])
    plt.yticks([0.5,1.5,2.5,3.5],["Controls","Current routines","Urgent","Emergency"])
    plt.savefig("./reports/figures/foundation_model/CF_4x2" + TASK +  "_" + str(FS) +"_stemi.png")


    # ROC curve STEMI
    fpr, tpr, _ = roc_curve(all_gt[indices_stemi], all_pred_prob[indices_stemi])
    roc_auc = auc(fpr, tpr)

    plt.figure()
    plt.plot(fpr, tpr, label=f"ROC curve (AUC = {roc_auc:.2f})")
    plt.plot([0, 1], [0, 1], "k--")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("Receiver Operating Characteristic STEMI")
    plt.legend(loc="lower right")
    plt.savefig("./reports/figures/foundation_model/ROC_" + TASK + "_" + str(FS) + "_STEMI.png")

    # Precision-Recall curve
    precision, recall, _ = precision_recall_curve(all_gt[indices_stemi], all_pred_prob[indices_stemi])
    ap = average_precision_score(all_gt[indices_stemi], all_pred_prob[indices_stemi])

    plt.figure()
    plt.plot(recall, precision, label=f"PR curve (AP = {ap:.2f})")
    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.title("Precision-Recall Curve STEMI")
    plt.legend(loc="upper right")
    plt.savefig("./reports/figures/foundation_model/PRC_" + TASK +  "_" + str(FS) +"_STEMI.png")


    indices_nstemi = y_test_info.index[(y_test_info["Indikasjon"] == "NSTEMI") | (y_test_info["Indikasjon"] == "UAP") | (y_test_info["Indikasjon"] == "ingen")].tolist()

    y_pred = (all_pred_prob >= 0.5).astype(int)
    cm_42 = confusion_matrix(y_val_unprocessed_labels[indices_nstemi], y_pred[indices_nstemi])
    df_cm = pd.DataFrame(
        cm_42[:,:2],
        index=["actual_0","actual_1","actual_2","actual_3"],
        columns=["pred_0","pred_1"]

    )


    mask = (y_pred.ravel() < 0.5) & (y_val_unprocessed_labels == 3)
    missed_MI = X_val[mask]
    os.makedirs("./reports/figures/val_mi_missed/", exist_ok=True)
    for num, ecg in enumerate(missed_MI):
        fig, axes = plt.subplots(3, 4, figsize=(15, 10))
        axes = axes.flatten()  # Flatten to make it easier to iterate
        # Iterate over the 12 plots
        fig.suptitle(f"ECG occlusion missed {num}")
        for i in range(12):
            ax = axes[i]  # Current subplot

            ax.plot(ecg[:,i], "k", lw=1.0)  # Plot each line with some transparency
            ax.set_title(f"Plot {i+1}")
            ax.set_xlabel("X-axis")
            ax.set_ylabel("Y-axis")


        # Adjust layout to prevent overlap
        plt.savefig(f"./reports/figures/val_mi_missed/id_{num}.png")

    mask = (y_pred.ravel() > 0.5) & (y_val_unprocessed_labels == 3)
    correct_MI = X_val[mask]
    os.makedirs("./reports/figures/val_mi_correct/", exist_ok=True)
    for num, ecg in enumerate(correct_MI):
        fig, axes = plt.subplots(3, 4, figsize=(15, 10))
        axes = axes.flatten()  # Flatten to make it easier to iterate
        # Iterate over the 12 plots
        fig.suptitle(f"ECG occlusion missed {num}")
        for i in range(12):
            ax = axes[i]  # Current subplot

            ax.plot(ecg[:,i], "k", lw=1.0)  # Plot each line with some transparency
            ax.set_title(f"Plot {i+1}")
            ax.set_xlabel("X-axis")
            ax.set_ylabel("Y-axis")


        # Adjust layout to prevent overlap
        plt.savefig(f"./reports/figures/val_mi_correct/id_{num}.png")



    plt.figure(figsize=(6,8))
    sns.heatmap(df_cm, annot=True, cmap="Blues", fmt="d")
    plt.title("4x2 Confusion Matrix NSTEMI")
    plt.ylabel("Actual")
    plt.xlabel("Predicted")
    plt.xticks([0.5,1.5],["Controls/NOMI","OMI"])
    plt.yticks([0.5,1.5,2.5,3.5],["Controls","Current routines","Urgent","Emergency"])
    plt.savefig("./reports/figures/foundation_model/CF_4x2" + TASK +  "_" + str(FS) +"_nstemi.png")

    # ROC curve NSTEMI
    fpr, tpr, _ = roc_curve(all_gt[indices_nstemi], all_pred_prob[indices_nstemi])
    roc_auc = auc(fpr, tpr)

    plt.figure()
    plt.plot(fpr, tpr, label=f"ROC curve (AUC = {roc_auc:.2f})")
    plt.plot([0, 1], [0, 1], "k--")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("Receiver Operating Characteristic NSTEMI")
    plt.legend(loc="lower right")
    plt.savefig("./reports/figures/foundation_model/ROC_" + TASK + "_" + str(FS) + "_NSTEMI.png")

    # Precision-Recall curve
    precision, recall, _ = precision_recall_curve(all_gt[indices_nstemi], all_pred_prob[indices_nstemi])
    ap = average_precision_score(all_gt[indices_nstemi], all_pred_prob[indices_nstemi])

    plt.figure()
    plt.plot(recall, precision, label=f"PR curve (AP = {ap:.2f})")
    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.title("Precision-Recall Curve NSTEMI")
    plt.legend(loc="upper right")
    plt.savefig("./reports/figures/foundation_model/PRC_" + TASK +  "_" + str(FS) +"_NSTEMI.png")
    """


if __name__ == '__main__':
    run(get_parser().parse_args(sys.argv[1:]))
