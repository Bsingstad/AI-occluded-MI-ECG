import argparse
import sys
import os
import shutil
import json
import random
import math
import time
from collections import Counter, OrderedDict
from time import gmtime, strftime
from torch.utils.data import WeightedRandomSampler, DataLoader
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
    MultiClassFocalLoss
)
from src.models.foundation_model import (
    ft_12lead_ECGFounder,
    ft_12lead_ECGFounder_ordinal,
    ft_12lead_ECGFounder_categorical,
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
from coral_pytorch.losses import coral_loss
from coral_pytorch.dataset import proba_to_label, label_to_levels, levels_from_labelbatch
import torch
import torch.nn.functional as F
from sklearn.preprocessing import label_binarize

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



def remap_to_5_classes(y, df_info):
    """Split label 3 into STEMI (3) and non-STEMI (4)."""
    y = np.asarray(y, dtype=int).copy()
    indikasjon = df_info["Indikasjon"].reset_index(drop=True).values
    mask_class3 = (y == 3)
    mask_stemi = np.array([v == "STEMI" for v in indikasjon])
    y[mask_class3 & ~mask_stemi] = 4
    return y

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
    NOTCH_FILTER = True
    MINMAX_SCALE = False
    LOW_PASS = True
    FS = 500
    TIME = 10
    ECG_LEN = int(FS * 10)
    TASK = "task5"
    #GAMMA_POSITIVE = 1.0
    #GAMMA_NEGATIVE = 1.0
    GAMMA = 1.0
    ALPHA = 0.5
    ECG_SAMPLE_PLOT = 102
    DATASET_DATE = "2026-02-16"
    use_coral = True



    wandb.init(
        project="AIECG-MI",
        config={
            "Epochs": EPOCHS, "Batch size": BATCH_SIZE, "Learning rate": LEARNING_RATE,
            "Remove baseline wander": RMV_BLW, "Notch filter": NOTCH_FILTER,
            "Lowpass filter": LOW_PASS, "MinMaxScaling": MINMAX_SCALE,
            "Sampling frequency": FS, "Dataset date": DATASET_DATE, "Task": TASK,
            "Loss": "CategoricalFocalLoss", "Balanced_batch": False,
            "Gamma": GAMMA, "Alpha": ALPHA, "n_classes": 5,
        }
    )

    df_dev = read_label_file(args.train_labels)
    df_test = read_label_file(args.test_labels)
    cv_split = read_cv_file(args.cv_files)

    fold_names = sorted([f for f in cv_split.keys() if f.startswith("Fold_")])

    for fold in fold_names:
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
            plot_12_lead_ecg(X_dev[ECG_SAMPLE_PLOT,:,:], sampling_rate=FS, description="notch_filter")

        if LOW_PASS == True:
            print("Applying low pass filter..")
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
            plot_12_lead_ecg(X_dev[ECG_SAMPLE_PLOT,:,:], sampling_rate=FS, description="minmax_scale")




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
        df_train = df_train.reset_index(drop=True)
        df_val = df_val.reset_index(drop=True)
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

        # Split class 3 into STEMI (3) and non-STEMI (4)
        y_train = remap_to_5_classes(y_train, df_train)
        y_val = remap_to_5_classes(y_val, df_val)

        #X_train, y_train = exclude_flat_ecgs(X_train, y_train)
        #X_val, y_val = exclude_flat_ecgs(X_val, y_val)

        if (TASK == "task5"):
            y_train = tf.keras.utils.to_categorical(y_train, num_classes=5)
            y_val = tf.keras.utils.to_categorical(y_val, num_classes=5)
            #y_test = tf.keras.utils.to_categorical(y_test)

        #X_train = X_train[:2000]
        #y_train = y_train[:2000]

        #X_val = X_val[:2000]
        #y_val = y_val[:2000]
        print(X_train.shape)
        print(y_train.shape)

        print("Klasser trening :",np.unique(y_train, return_counts=True))
        print("Klasser validering :",np.unique(y_val, return_counts=True))
        #print("Klasser test :",np.unique(y_test, return_counts=True))
        #y_train = np.expand_dims(y_train,1)
        n_classes = 5

        y_train = np.asarray(y_train)
        #y_train = np.expand_dims(y_train, 1)
        #y_val = np.expand_dims(y_val, 1)

        print("y_train: ",y_train.shape)

        weight_decay = 1e-5
        early_stop_lr = 1e-5
        device = torch.device('cuda:0')

        saved_dir = './eval/'
        os.makedirs('./eval/', exist_ok=True)

        pth = './12_lead_ECGFounder.pth'
        model = ft_12lead_ECGFounder_categorical(device, pth, n_classes, linear_prob=False)

        ###############################
        # Added balanced batch sampler
        ###############################

        # Convert labels to a simple 1D tensor of integers (if not already)
        labels = torch.tensor(np.argmax(y_train, axis=1) if y_train.ndim > 1 else y_train)

        # Compute class counts
        class_sample_counts = np.bincount(labels)
        print("Class sample counts:", class_sample_counts)

        ################################

        train_dataset = ECGDataset(X_train, y_train)
        trainloader = DataLoader(
            train_dataset,
            batch_size=BATCH_SIZE,
            #sampler=sampler,
            shuffle=True, #shuffle is here replaced with sampler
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
        
        #criterion = nn.CrossEntropyLoss()
        criterion = MultiClassFocalLoss(alpha=[ALPHA] * n_classes, gamma=GAMMA).to(device)

        epochs_schedule = [
            (2, []),                    # Stage 1: only CoralLayer
            (2, ["conv3", "conv2"]),    # Stage 2: last conv layers
            (2, ["se_fc1", "se_fc2"]),  # Stage 3: SE block
            (2, "all")                  # Stage 4: full fine-tune
        ]
        lr_schedule = [1e-2, 1e-3, 1e-4, 1e-5]

        step = 0
        best_val_auroc = 0.
        total_steps_per_epoch = len(trainloader)
        eval_steps = total_steps_per_epoch

        for stage, (n_epochs, keywords) in enumerate(epochs_schedule):
            if keywords == "all":
                for param in model.parameters():
                    param.requires_grad = True
            else:
                unfreeze_by_keywords(model, keywords)

            optimizer = AdamMuon(model.parameters(), lr=lr_schedule[stage])
            print(f"\n--- Stage {stage+1}: lr={lr_schedule[stage]} ---")
            print_trainable_params(model)
            for epoch in range(n_epochs):
                for batch in tqdm(trainloader, desc='Training'):
                    input_x, input_y = tuple(t.to(device) for t in batch)
                    input_y = input_y.squeeze(-1)
                    optimizer.zero_grad()
                    logits = model(input_x)  # shape: (batch, n_classes)
                    loss = criterion(logits, input_y)
                    loss.backward()
                    optimizer.step()
                    step += 1

                    if step % eval_steps == 0:
                        print(f'Epoch {epoch} step {step}')
                        model.eval()
                        all_labels, all_preds = [], []

                        with torch.no_grad():
                            for val_batch in tqdm(valloader, desc="Validation", leave=True):
                                input_x, input_y = tuple(t.to(device) for t in val_batch)
                                input_y = input_y.squeeze(-1).long()
                                logits = model(input_x)
                                probs = torch.softmax(logits, dim=1)  # get probabilities for ROC/PRC
                                all_preds.append(probs.cpu())
                                all_labels.append(input_y.cpu())

                        all_preds = torch.cat(all_preds)
                        all_labels = torch.cat(all_labels)
                        all_labels_bin = label_binarize(all_labels, classes=[0, 1, 2, 3, 4])  # shape: (n_samples, n_classes)

                        n_classes = all_labels_bin.shape[1]
                        for i in range(n_classes):
                            fpr, tpr, _ = roc_curve(all_labels_bin[:, i], all_preds[:, i])
                            roc_auc = auc(fpr, tpr)
                            precision, recall, _ = precision_recall_curve(all_labels_bin[:, i], all_preds[:, i])
                            prc_auc = auc(recall, precision)
                            print(f"Class {i} ROC AUC: {roc_auc:.3f}, PRC AUC: {prc_auc:.3f}")

                            wandb.log({f"val_AUROC_class{i}": roc_auc, f"val_AUPRC_class{i}": prc_auc}, step=step)

                        val_auroc = roc_auc  # use last class AUROC for model selection

                        # Save best model
                        is_best = val_auroc > best_val_auroc
                        if is_best:
                            best_val_auroc = val_auroc
                            print('==> Saving new best model!')
                            save_checkpoint({
                                'epoch': epoch,
                                'step': step,
                                'state_dict': model.state_dict(),
                                'optimizer': optimizer.state_dict(),
                                #'scheduler': scheduler.state_dict(),
                                'val_auroc': float(val_auroc),
                            }, saved_dir)

                        # Update scheduler and check early stop
                        #scheduler.step(val_auroc)
                        #current_lr = optimizer.param_groups[0]['lr']
                        #if current_lr < early_stop_lr:
                        #    print("Early stop triggered")
                        #    exit()

                        model.train()  # back to training mode

        #best_checkpoint = None
        #for f in os.listdir(saved_dir):
        #    if f.startswith("checkpoint_") and f.endswith(".pth"):
        #        best_checkpoint = os.path.join(saved_dir, f)
        #if best_checkpoint is None:
        #    raise FileNotFoundError("No checkpoint found in ./eval/")

        #print(f"Loading best model weights from {best_checkpoint}")
        #checkpoint = torch.load(best_checkpoint, map_location=device)
        #model.load_state_dict(checkpoint["state_dict"])
        model.to(device)
        model.eval()
        """
        # Remove CORAL head weights due to class mismatch
        for key in list(state_dict.keys()):
            if "dense" in key or "coral_layers" in key:
                print(f"Skipping {key} due to size mismatch or output change")
                del state_dict[key]

        # Load the rest
        model.load_state_dict(state_dict, strict=False)

        model.to(device)
        """
        model.eval()
        all_labels, all_preds = [], []
        with torch.no_grad():
            for batch in tqdm(valloader, desc="Validation", leave=True):
                input_x, input_y = tuple(t.to(device) for t in batch)
                input_y = input_y.squeeze(-1).long()  # shape: (batch_size,)
                logits = model(input_x)
                prob_pred = torch.softmax(logits, dim=1)
                all_preds.append(prob_pred.cpu())
                all_labels.append(input_y.cpu())

        all_preds = torch.cat(all_preds)           # (n_samples, n_classes)
        all_labels = torch.cat(all_labels)         # (n_samples,)

        # Convert to numpy
        # --- Your data (example) ---
        y_score = all_preds.numpy()                    # (500, 4)
        y_true = all_labels.numpy()                    # (500,)
        y_pred = np.argmax(y_score, axis=1)            # (500,)
        y_pred_onehot = np.eye(n_classes)[y_pred]

        all_classes = [0, 1, 2, 3, 4]
        n_classes = len(all_classes)
        y_true_bin = label_binarize(y_true, classes=all_classes)  # (n_samples, 5)

        for i in range(n_classes):
            # ROC & PRC
            fpr, tpr, _ = roc_curve(y_true_bin[:, i], y_score[:, i])
            roc_auc = auc(fpr, tpr)
            precision, recall, _ = precision_recall_curve(y_true_bin[:, i], y_score[:, i])
            prc_auc = auc(recall, precision)
            print(f"Class {i} ROC AUC: {roc_auc:.3f}, PRC AUC: {prc_auc:.3f}")

            # Confusion Matrix: 1D only
            true_bin = (y_true == i).astype(int)
            pred_bin = (y_pred == i).astype(int)
            print(true_bin[:,i].shape)
            print(y_pred_onehot.shape)
            cf = confusion_matrix(true_bin[:,i], y_pred_onehot[:,i], labels=[0, 1])
            print(cf)
            tn, fp, fn, tp = np.asarray(cf).ravel()
            print(f"Class {i} - TN:{tn} FP:{fp} FN:{fn} TP:{tp}")

            sensitivity = tp / (tp + fn) if (tp + fn) > 0 else 0
            specificity = tn / (tn + fp) if (tn + fp) > 0 else 0
            precision_metric = tp / (tp + fp) if (tp + fp) > 0 else 0
            print(f"Sensitivity: {sensitivity:.3f}, Specificity: {specificity:.3f}, Precision: {precision_metric:.3f}")

            wandb.log({
                f"final_val/AUROC_class{i}": roc_auc,
                f"final_val/AUPRC_class{i}": prc_auc,
                f"final_val/Sensitivity_class{i}": sensitivity,
                f"final_val/Specificity_class{i}": specificity,
                f"final_val/Precision_class{i}": precision_metric,
            })

        # Log overall confusion matrix for the fold
        log_confusion_matrix(np.argmax(y_true, axis=1), y_pred, fold, epoch)
        del X_train, X_val, y_train, y_val
        del train_dataset, val_dataset, trainloader, valloader
        del model, optimizer, criterion#, scheduler
        del all_preds, all_labels
        shutil.rmtree(saved_dir)

    wandb.finish()



if __name__ == '__main__':
    run(get_parser().parse_args(sys.argv[1:]))
