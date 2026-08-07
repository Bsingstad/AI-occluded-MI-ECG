import argparse
import sys
import os
import gc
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
from torch.utils.data import Dataset, DataLoader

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
    CoralFocalLoss
)
from src.models.foundation_model import (
    ft_12lead_ECGFounder,
    ft_12lead_ECGFounder_ordinal,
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
    safe_lowpass_filter,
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

import neptune
from coral_pytorch.losses import coral_loss
from coral_pytorch.dataset import proba_to_label, label_to_levels, levels_from_labelbatch
import torch
import torch.nn.functional as F
from sklearn.preprocessing import label_binarize

def log_confusion_matrix(ntune, all_labels, all_preds, fold_idx, epoch=None):

    cm = confusion_matrix(all_labels, all_preds)


    # Save numeric matrix
    ntune[f"confusion_matrices/fold_{fold_idx}/data"].append(
        {"epoch": epoch, "matrix": cm.tolist()}
    )

    # Save image
    fig, ax = plt.subplots(figsize=(5,5))
    sns.heatmap(cm, annot=True, fmt=".2f", cmap="Blues",
                xticklabels=[f"Class {i}" for i in range(cm.shape[0])],
                yticklabels=[f"Class {i}" for i in range(cm.shape[0])],
                ax=ax)
    ax.set_xlabel("Predicted label")
    ax.set_ylabel("True label")
    ax.set_title(f"Fold {fold_idx} Confusion Matrix (Epoch {epoch})")
    plt.tight_layout()

    ntune[f"confusion_matrices/fold_{fold_idx}/image"].append(fig)
    plt.close(fig)

def coral_probs(logits):
    # logits: shape [batch_size, K-1]
    sig = torch.sigmoid(logits)
    # prepend 1 and append 0 for difference calculation
    prob = torch.cat([torch.ones_like(sig[:, :1]), sig], dim=1) - \
           torch.cat([sig, torch.zeros_like(sig[:, :1])], dim=1)
    return prob  # shape [batch_size, K]

os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'  # Suppress TF warnings

def save_checkpoint(state, path):
    filename = 'checkpoint_{0}_{1:.4f}.pth'.format(state['step'], state['val_auroc'])
    filename = os.path.join(path, filename)
    torch.save(state, filename)

def unfreeze_blocks(model, n_blocks_to_unfreeze):
    """
    Unfreeze the last n_blocks_to_unfreeze blocks of the model.
    Assumes model.blocks is a list of sequential blocks.
    """
    # Always unfreeze the dense layer
    for param in model.dense.parameters():
        param.requires_grad = True

    # Get all blocks
    blocks = list(model.blocks)  # adjust if your Net1D naming is different

    # Unfreeze the last n_blocks_to_unfreeze blocks
    for block in blocks[-n_blocks_to_unfreeze:]:
        for param in block.parameters():
            param.requires_grad = True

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
    EPOCHS = 5
    BATCH_SIZE = 32
    LEARNING_RATE = 1e-3
    RMV_BLW = True
    STD_SCALE = False
    LOW_PASS = True
    NOTCH_FILTER = True
    MINMAX_SCALE = False
    FS = 500
    TIME = 10
    ECG_LEN = int(FS * 10)
    TASK = "task4"
    #GAMMA_POSITIVE = 1.0
    #GAMMA_NEGATIVE = 1.0
    #GAMMA = 1.0
    GAMMA = 0.5
    ALPHA = [0.6, 0.5, 0.5]
    IMPORTANCE = torch.tensor([2.0, 0.7, 0.5])
    ECG_SAMPLE_PLOT = 102
    DATASET_DATE = "2026-02-16"
    use_coral = True

    #for minmax_scale in [True, False]:
    #    for notch_filt in [True, False]:
    #        for low_pass in [True, False]:
    #            for rmv_blw in [True, False]:

    #                RMV_BLW = rmv_blw
    #                LOW_PASS = low_pass
    #                NOTCH_FILTER = notch_filt
    #                MINMAX_SCALE = minmax_scale

    ntune = neptune.init_run(
        project="SSCP/AIECG-MI",
        api_token="eyJhcGlfYWRkcmVzcyI6Imh0dHBzOi8vYXBwLm5lcHR1bmUuYWkiLCJhcGlfdXJsIjoiaHR0cHM6Ly9hcHAubmVwdHVuZS5haSIsImFwaV9rZXkiOiIzMGUyN2Q2ZS05MjVkLTRlMzItODYwZS0yODQ3ZWU3ZTdmMmEifQ==",
        )  # TODO: put token in config file
    params = {"Epochs": EPOCHS, "Batch size": BATCH_SIZE, "Learning rate": LEARNING_RATE, "Remove baseline wander":RMV_BLW, "Notch filter": NOTCH_FILTER, "Lowpass filter": LOW_PASS, "MinMaxScaling": MINMAX_SCALE, "Sampling frequency":FS, "Dataset date": DATASET_DATE, "Task": TASK}
    ntune["parameters"] = params
    loss_params = {"Loss": "CoralOrdinalFocalLoss", "Gamma": GAMMA, "Alpha": ALPHA}
    ntune["parameters_loss"] = loss_params

    df_dev = read_label_file(args.train_labels)
    #df_test = read_label_file(args.test_labels)
    cv_split = read_cv_file(args.cv_files)
    fold_names = sorted([f for f in cv_split.keys() if f.startswith("Fold_")])
       


    for fold in fold_names:


        fold_names = sorted([f for f in cv_split.keys() if f.startswith("Fold_")])
        print(f"\n=== Training on {fold} ===")

        train_name = "train_ecgs_" + fold
        test_name = "test_ecgs_" + fold

        train_path = "./data/processed/" + train_name + "_" + str(FS) + "hz.npy"
        test_path = "./data/processed/" + test_name + "_" + str(FS) + "hz.npy"

        df_train = df_dev.iloc[cv_split[fold]["Train"]]
        df_val = df_dev.iloc[cv_split[fold]["Val"]]

        data = load_ecg(args.data_folder, df_dev["jobID"], FS, name=train_name)
        #data.to_csv("./ecg_data.csv")
        #load_ecg(args.data_folder, df_test["jobID"], FS, name=test_name)
        jobid = df_dev["jobID"]
        print("lenght job id: ", jobid.shape[0])
        print("lenght unique job id: ", jobid.nunique())

        X_dev = np.load(train_path)
        #X_test = np.load(test_path)

        if RMV_BLW == True:
            print("Removing baseline wander..")
            X_dev = remove_baseline_wander(X_dev, fs = FS)
            #plot_12_lead_ecg(X_dev[ECG_SAMPLE_PLOT,:,:], sampling_rate=FS, description="baseline_removal")

        if NOTCH_FILTER == True:
            print("Applying notch filter..")
            X_dev = notch_filter(X_dev)
            #plot_12_lead_ecg(X_dev[ECG_SAMPLE_PLOT,:,:], sampling_rate=FS, description="notch_filter")

        if LOW_PASS == True:
            print("Applying low pass filter..")
            #X_dev = safe_lowpass_filter(X_dev)
            X_dev = lowpass_filter(X_dev)
            #plot_12_lead_ecg(X_dev[ECG_SAMPLE_PLOT,:,:], sampling_rate=FS, description="lowpass_filter")

        if STD_SCALE == True:
            print("Applying standard scaler..")
            X_dev = scale_pr_patient_pr_lead(X_dev)
            #X_train, X_val = scale_signals(X_train, X_val, "./models/scaler/" + model_str)
            #plot_12_lead_ecg(X_dev[ECG_SAMPLE_PLOT,:,:], sampling_rate=FS, description="std_scale")

        if MINMAX_SCALE == True:
            print("Applying MinMax scaler..")
            X_dev = minmax_scale_pr_patient_pr_lead(X_dev)
            #X_train, X_val = scale_signals(X_train, X_val, "./models/scaler/" + model_str)
            #plot_12_lead_ecg(X_dev[ECG_SAMPLE_PLOT,:,:], sampling_rate=FS, description="minmax_scale")



        X_train = X_dev[cv_split[fold]["Train"]]
        X_val = X_dev[cv_split[fold]["Val"]]
        jobid_train = jobid[cv_split[fold]["Train"]]
        jobid_val = jobid[cv_split[fold]["Val"]]

        jobid_train = np.asarray(jobid_train)

        print(f"Total number of ECGs in train set: {X_train.shape[0]}")
        print(f"Total number of ECGs in val set: {X_val.shape[0]}")
        #print(f"Total number of ECGs in test set: {X_test.shape[0]}")


        X_train, jobid_train, df_train = inclusion_exclusion_new(X_train, jobid_train, df_train, TASK)
        X_val, jobid_val, df_val = inclusion_exclusion_new(X_val, jobid_val, df_val, TASK)
        #X_test, df_test = inclusion_exclusion_new(X_test, df_test, TASK)

        print(f"Total number of ECGs in train set (after exclusions): {X_train.shape[0]}")
        print(f"Total number of ECGs in val set (after exclusions): {X_val.shape[0]}")
        #print(f"Total number of ECGs in test set (after exclusions): {X_val.shape[0]}")

        #plot_12_lead_ecg(X_train[ECG_SAMPLE_PLOT,:,:], sampling_rate=FS, description="before_preprocessing")



        y_train = df_train["label"]
        y_val = df_val["label"]
        y_val_unprocessed_labels = y_val.copy()
        y_val_unprocessed_labels =y_val_unprocessed_labels.reset_index()

        y_val_info = df_val[["checked_bangin","Indikasjon"]].reset_index()
        print("y_val_info:", y_val_info.shape)
        #y_test = df_test["label"]

        y_train = preprocess_labels(y_train, TASK)
        y_val = preprocess_labels(y_val, TASK)
        #y_test = preprocess_labels(y_test, TASK)
        #plot_12_lead_ecg(X_train[ECG_SAMPLE_PLOT,:,:], sampling_rate=FS, description="signal_quality_check")

        #X_train, y_train = exclude_flat_ecgs(X_train, y_train)
        #X_val, y_val = exclude_flat_ecgs(X_val, y_val)


        if (TASK == "task5"):
            y_train = tf.keras.utils.to_categorical(y_train)
            y_val = tf.keras.utils.to_categorical(y_val)
            #y_test = tf.keras.utils.to_categorical(y_test)

        #X_train = X_train[:500]
        #y_train = y_train[:500]

        #X_val = X_val[:500]
        #y_val = y_val[:500]
        print(X_train.shape)
        print(y_train.shape)

        print("Klasser trening :",np.unique(y_train, return_counts=True))
        print("Klasser validering :",np.unique(y_val, return_counts=True))
        #print("Klasser test :",np.unique(y_test, return_counts=True))
        #y_train = np.expand_dims(y_train,1)
        #n_classes = y_train.shape[1]
        n_classes = 4 #np.unique(y_train).shape[-1]
        y_train = np.asarray(y_train)
        y_train = np.expand_dims(y_train, 1)
        y_val = np.expand_dims(y_val, 1)

        print("y_train: ",y_train.shape)

        weight_decay = 1e-5
        early_stop_lr = 1e-5
        device = torch.device('cuda:0')

        saved_dir = './eval/'
        os.makedirs('./eval/', exist_ok=True)

        pth = './12_lead_ECGFounder.pth'
        model = ft_12lead_ECGFounder_ordinal(device, pth, n_classes, linear_prob=False)

        train_dataset = ECGDataset(X_train, y_train)
        trainloader = DataLoader(
            train_dataset,
            batch_size=BATCH_SIZE,
            shuffle=True,
            num_workers=0  # 🔥 Important to avoid fork + JAX issue
        )

        val_dataset = ECGDataset(X_val, y_val)
        valloader = DataLoader(
            val_dataset,
            batch_size=BATCH_SIZE,
            shuffle=False,
            num_workers=0  # 🔥 Important to avoid fork + JAX issue
        )
        """
        test_dataset = ECGDataset(X_test, y_test)
        testloader = DataLoader(
            test_dataset,
            batch_size=32,
            shuffle=True,
            num_workers=0  # 🔥 Important to avoid fork + JAX issue
        )
        """
        #criterion = nn.BCEWithLogitsLoss()
        #criterion = AsymmetricFocalLossMultiLabel(gamma_pos=GAMMA_POSITIVE, gamma_neg=GAMMA_NEGATIVE, alpha=ALPHA)
        #criterion = coral_loss()

        print("###################")
        print("n_classes: ",n_classes)
        print("###################")


        #optimizer = optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
        optimizer = AdamMuon(model.parameters(), lr=LEARNING_RATE)
        scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=1, factor=0.1, mode='max', verbose=True)
        criterion = CoralFocalLoss(gamma=GAMMA, alpha=ALPHA, 
                                   importance_weights=IMPORTANCE
                                   )
        step = 0
        best_val_auroc = 0.
        total_steps_per_epoch = len(trainloader)
        eval_steps = total_steps_per_epoch
        current_lr = LEARNING_RATE

        for epoch in range(EPOCHS):
            for batch in tqdm(trainloader,desc='Training'):
                input_x, input_y = tuple(t.to(device) for t in batch)
                input_y = input_y.squeeze(-1)
                input_y = input_y.int()
                outputs = model(input_x)
                levels = levels_from_labelbatch(input_y, n_classes).to(outputs.device)
                loss = criterion(outputs, levels)
                #loss = coral_loss(outputs, levels, reduction='mean')
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                step += 1

                if step % eval_steps == 0:
                    print('Epoch {} step {}'.format(epoch, step))
                    model.eval()
                    prog_iter = tqdm(valloader, desc="Validation", leave=True)
                    all_labels, all_preds = [], []
                    with torch.no_grad():
                        for batch_idx, batch in enumerate(prog_iter):
                            input_x, input_y = tuple(t.to(device) for t in batch)
                            input_y = input_y.squeeze(-1)
                            logits = model(input_x)
                            prob_pred = coral_probs(logits)
                            #pred = torch.sigmoid(logits)

                            #prob_pred = proba_to_label(pred)
                            all_preds.append(prob_pred.cpu())
                            all_labels.append(input_y.cpu())
                    all_preds = torch.cat(all_preds)
                    all_labels = torch.cat(all_labels)
                    all_labels = label_binarize(all_labels, classes=[0, 1, 2, 3])  # shape: (n_samples, n_classes)

                    n_classes = all_labels.shape[1]
                    for i in range(n_classes):
                        fpr, tpr, _ = roc_curve(all_labels[:, i], [p[i] for p in all_preds])
                        roc_auc = auc(fpr, tpr)
                        print(f"Class {i} ROC AUC: {roc_auc:.3f}")

                        precision, recall, _ = precision_recall_curve(all_labels[:, i], [p[i] for p in all_preds])
                        prc_auc = auc(recall, precision)
                        print(f"Class {i} PRC AUC: {prc_auc:.3f}")

                        ntune[f"val_AUROC_epoch_history_class{i}"].append(roc_auc)
                        ntune[f"val_AUPRC_epoch_history_class{i}"].append(prc_auc)

                    val_auroc = roc_auc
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
                            'scheduler': scheduler.state_dict(),
                            'val_auroc': float(val_auroc) if val_auroc is not None else 0.0,
                        }, saved_dir)

                    scheduler.step(val_auroc)
                    ### early stop
                    current_lr = optimizer.param_groups[0]['lr']
                    if current_lr < early_stop_lr:
                        print("Early stop")
                        exit()

                    model.train()   # <-- switch back to training model


        best_checkpoint = None
        for f in os.listdir(saved_dir):
            if f.startswith("checkpoint_") and f.endswith(".pth"):
                best_checkpoint = os.path.join(saved_dir, f)
        if best_checkpoint is None:
            raise FileNotFoundError("No checkpoint found in ./eval/")

        print(f"Loading best model weights from {best_checkpoint}")
        checkpoint = torch.load(best_checkpoint, map_location=device)
        state_dict = checkpoint["state_dict"]

        # Remove CORAL head weights due to class mismatch
        for key in list(state_dict.keys()):
            if "dense" in key or "coral_layers" in key:
                print(f"Skipping {key} due to size mismatch or output change")
                del state_dict[key]

        # Load the rest
        model.load_state_dict(state_dict, strict=False)

        model.to(device)

        model.eval()
        prog_iter = tqdm(valloader, desc="Validation", leave=True)
        all_labels, all_preds = [], []
        with torch.no_grad():
            for batch_idx, batch in enumerate(prog_iter):
                input_x, input_y = tuple(t.to(device) for t in batch)
                input_y = input_y.squeeze(-1)
                logits = model(input_x)
                prob_pred = coral_probs(logits)
                #pred = torch.sigmoid(logits)

                #prob_pred = proba_to_label(pred)
                all_preds.append(prob_pred.cpu())
                all_labels.append(input_y.cpu())
        all_preds = torch.cat(all_preds)
        all_labels = torch.cat(all_labels)
        all_labels = label_binarize(all_labels, classes=[0, 1, 2, 3])  # shape: (n_samples, n_classes)

        n_classes = all_labels.shape[1]

        y_pred_class = np.argmax(all_preds, axis=1)
        y_true_class = np.argmax(all_labels, axis=1)

        for i in range(n_classes):
            fpr, tpr, _ = roc_curve(all_labels[:, i], [p[i] for p in all_preds])
            roc_auc = auc(fpr, tpr)
            print(f"Class {i} ROC AUC: {roc_auc:.3f}")

            precision, recall, _ = precision_recall_curve(all_labels[:, i], [p[i] for p in all_preds])
            prc_auc = auc(recall, precision)
            print(f"Class {i} PRC AUC: {prc_auc:.3f}")

            y_true_bin = (y_true_class == i)
            y_pred_bin = (y_pred_class == i)

            tn, fp, fn, tp = confusion_matrix(y_true_bin, y_pred_bin, labels=[0, 1]).ravel()

            # --- Metrics ---
            sensitivity = tp / (tp + fn) if (tp + fn) > 0 else 0
            specificity = tn / (tn + fp) if (tn + fp) > 0 else 0
            precision = tp / (tp + fp) if (tp + fp) > 0 else 0
            print(f"Sensitivity: {sensitivity:.3f}, Specificity: {specificity:.3f}, Precision: {precision:.3f}")


            ntune[f"Final_val_AUROC_class{i}"].append(roc_auc)
            ntune[f"Final_val_AUPRC_class{i}"].append(prc_auc)
            ntune[f"Final_val_Sensitivity_class{i}"].append(sensitivity)
            ntune[f"Final_val_Specificity_class{i}"].append(specificity)
            ntune[f"Final_val_Precision_class{i}"].append(precision)
            # --- Compute STEMI / NSTEMI subgroup metrics for class 3 ---
            # Only valid if 'y_val_info' is available
            try:
                if i == 3:  # Only for class 3 (MI class)
                    print("\n=== STEMI / NSTEMI subgroup evaluation (class 3) ===")

                    # Extract true labels and predicted probabilities for class 3
                    all_gt = all_labels[:, 3]  # Ground truth for class 3
                    all_pred_prob = all_preds[:, 3]  # Model's predicted probability for class 3

                    # Indices for subgroup selection
                    indices_nstemi = y_val_info.index[
                        (y_val_info["Indikasjon"].isin(["NSTEMI", "UAP", "ingen"]))
                    ].tolist()

                    indices_stemi = y_val_info.index[
                        (y_val_info["Indikasjon"].isin(["STEMI", "ingen"]))
                    ].tolist()

                    # --- STEMI ---
                    if len(indices_stemi) > 0:
                        fpr_stemi, tpr_stemi, _ = roc_curve(all_gt[indices_stemi], all_pred_prob[indices_stemi])
                        roc_auc_stemi = auc(fpr_stemi, tpr_stemi)
                        prc_stemi = average_precision_score(all_gt[indices_stemi], all_pred_prob[indices_stemi])
                        print(f"STEMI ROC-AUC: {roc_auc_stemi:.3f}, PRC-AUC: {prc_stemi:.3f}")
                        ntune["Final_val_ROC_stemi"].append(roc_auc_stemi)
                        ntune["Final_val_PRC_stemi"].append(prc_stemi)

                    # --- NSTEMI ---
                    if len(indices_nstemi) > 0:
                        fpr_nstemi, tpr_nstemi, _ = roc_curve(all_gt[indices_nstemi], all_pred_prob[indices_nstemi])
                        roc_auc_nstemi = auc(fpr_nstemi, tpr_nstemi)
                        prc_nstemi = average_precision_score(all_gt[indices_nstemi], all_pred_prob[indices_nstemi])
                        print(f"NSTEMI ROC-AUC: {roc_auc_nstemi:.3f}, PRC-AUC: {prc_nstemi:.3f}")
                        ntune["Final_val_ROC_nstemi"].append(roc_auc_nstemi)
                        ntune["Final_val_PRC_nstemi"].append(prc_nstemi)

            except Exception as e:
                warnings.warn(f"Failed to compute STEMI/NSTEMI subgroup metrics: {e}")
        # Compute confusion matrix
        log_confusion_matrix(ntune, y_true_class, y_pred_class, fold, epoch)
        shutil.rmtree(saved_dir)


        model.to("cpu")

        del X_train, X_val, y_train, y_val
        del train_dataset, val_dataset, trainloader, valloader
        del model, optimizer, scheduler, criterion
        del all_preds, all_labels

        torch.cuda.empty_cache()
        gc.collect()
    ntune.stop()





if __name__ == '__main__':
    run(get_parser().parse_args(sys.argv[1:]))
