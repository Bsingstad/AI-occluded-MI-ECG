import argparse
import sys
import yaml
from sklearn.model_selection import train_test_split
import pandas as pd
import numpy as np
from tqdm import tqdm
import tensorflow as tf
from src.models.utils import *
from src.models.model import build_inception_model, build_convNeXt_model, build_xresnet101
import matplotlib.pyplot as plt
import os
import coral_ordinal as coral
from scipy import signal
import shutil
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import (
    roc_curve, auc,
    precision_recall_curve, average_precision_score,
    confusion_matrix, ConfusionMatrixDisplay
)
from tensorflow.keras.models import Model
import seaborn as sns
from src.models.model import *
from src.models.model_new import *
from src.models.utils import get_best_hyperparameters
from src.models.foundation_model import ft_12lead_ECGFounder, binary_eval_with_dynamic_thresh
from src.models.train_model import run_training
from src.data.ecg.preprocess import exclude_flat_ecgs,process_ecg_signals,read_label_file, ecg_id_to_df, merge_labels_and_ecg_id, inclusion_exclusion,inclusion_exclusion_new, read_config_file, load_data, preprocess_labels, parse_csv
from src.data.ecg.load_data import load_ecg, BalancedBatchGeneratorECG, BalancedBatchGeneratorBinary, batch_generator, generate_data, read_cv_file
from src.data.ecg.augmentation import scale_pr_patient_pr_lead, scale_all_signals, standardize_ecg_signals, myscaler, preprocess_signals,scheduler, create_ecg_dataloader, random_shift_ecg_numpy, augment_ecg_batch, add_noise, remove_baseline_wander, scale_signals, notch_filter
from src.visualization.visualize import plot_12_lead_ecg
from src.data.labels.metrics import compute_metrics
import psutil
import json
from sklearn.metrics import precision_score, recall_score, confusion_matrix
from cleanlab.filter import find_label_issues
from cleanlab.outlier import OutOfDistribution
import cleanlab
import umap
import math
import os
import shutil
import h5py
import numpy as np
from time import gmtime, strftime
from matplotlib import pyplot as plt
from collections import Counter, OrderedDict


from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, roc_auc_score, average_precision_score, f1_score, confusion_matrix, balanced_accuracy_score, roc_curve
from sklearn.utils import resample
from sklearn.metrics import average_precision_score

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset
from tqdm import tqdm
import warnings

os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'  # Suppress warnings and info messages

import numpy as np
import torch
from torch.utils.data import Dataset
import torch.nn.functional as F
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from torch.utils.data import Dataset


def save_checkpoint(state, path):
    filename = 'checkpoint_{0}_{1:.4f}.pth'.format(state['step'], state['val_auroc'])
    filename = os.path.join(path, filename)
    torch.save(state, filename)

import torch
from torch.optim import Adam, AdamW
from torch.optim.optimizer import Optimizer
# from src.optimizer.newton_schulz import zeropower_via_newtonschulz5

def zeropower_via_newtonschulz5(G, steps=5, eps=1e-7):
    assert len(G.shape) == 2
    a, b, c = (3.4445, -4.7750, 2.0315)
    X = G.bfloat16()
    X /= X.norm() + eps  # ensure top singular value <= 1
    if G.size(0) > G.size(1):
        X = X.T
    for _ in range(steps):
        A = X @ X.T
        B = b * A + c * A @ A
        X = a * X + B @ X
    if G.size(0) > G.size(1):
        X = X.T
    return X

class Muon(torch.optim.Optimizer):
    def __init__(self, params, lr=1e-3, momentum=0):
        defaults = dict(lr=lr, momentum=momentum)
        super().__init__(params, defaults)

    def step(self):
        for group in self.param_groups:
            lr = group["lr"]
            momentum = group["momentum"]
            for p in group["params"]:
                g = p.grad
                if g is None:
                    continue
                state = self.state[p]

                if "momentum_buffer" not in state:
                    state["momentum_buffer"] = torch.zeros_like(g)
                buf = state["momentum_buffer"]
                buf.mul_(momentum).add_(g)
                g = g.add(buf, alpha=momentum)

                update = zeropower_via_newtonschulz5(g.reshape(len(g), -1)).view(g.shape)  # whiten the update
                p.data.add_(update, alpha=-lr)  # take a step


class AdamMuon(Optimizer):
    def __init__(self, params, lr=1e-3, momentum=0.95, betas=(0.9, 0.999), eps=1e-8, weight_decay=0):
        muon_params, adam_params = [], []
        if isinstance(params, (list, tuple)) and isinstance(params[0], dict):
            for group in params:
                for p in group['params']:
                    if p.ndim > 1:
                        muon_params.append(p)
                    else:
                        adam_params.append(p)
        else:
            for p in params:
                if p.ndim > 1:
                    muon_params.append(p)
                else:
                    adam_params.append(p)

        self.muon = Muon(muon_params, lr=lr, momentum=momentum) if muon_params else None
        self.adam = Adam(adam_params, lr=lr, betas=betas, eps=eps, weight_decay=weight_decay) if adam_params else None

        # Combine param groups for compatibility with PyTorch schedulers
        param_groups = []
        if self.muon:
            for g in self.muon.param_groups:
                g["optimizer"] = "muon"
                param_groups.append(g)
        if self.adam:
            for g in self.adam.param_groups:
                g["optimizer"] = "adam"
                param_groups.append(g)

        defaults = dict(lr=lr, momentum=momentum, betas=betas, eps=eps, weight_decay=weight_decay)
        super().__init__(param_groups, defaults)

    def step(self, closure=None):
        loss = None
        if closure is not None:
            loss = closure()

        if self.muon:
            self.muon.step()
        if self.adam:
            self.adam.step()

        return loss

    def zero_grad(self, set_to_none=False):
        if self.muon:
            self.muon.zero_grad(set_to_none=set_to_none)
        if self.adam:
            self.adam.zero_grad(set_to_none=set_to_none)

import torch
import torch.nn as nn
import torch.nn.functional as F

# https://openaccess.thecvf.com/content/ICCV2021/papers/Ridnik_Asymmetric_Loss_for_Multi-Label_Classification_ICCV_2021_paper.pdf



class AsymmetricFocalLoss(nn.Module):
    def __init__(self, gamma_pos=2.0, gamma_neg=1.0, alpha=0.5, reduction='mean'):
        """
        gamma_pos: focusing parameter for positive class (FN control)
        gamma_neg: focusing parameter for negative class (FP control)
        alpha: weighting factor for class imbalance (0 < alpha < 1)
               higher alpha -> more weight on positive class
        reduction: 'mean', 'sum', or 'none'
        """
        super(AsymmetricFocalLoss, self).__init__()
        self.gamma_pos = gamma_pos
        self.gamma_neg = gamma_neg
        self.alpha = alpha
        self.reduction = reduction

    def forward(self, inputs, targets):
        """
        inputs: raw logits (N,)
        targets: binary labels (N,) -> 0 or 1
        """
        if inputs.ndim != 1:
            raise ValueError("Expected 1D logits (N,) for binary classification.")

        probs = torch.sigmoid(inputs)
        targets = targets.float()

        # For positive targets
        pos_loss = -self.alpha * (1 - probs) ** self.gamma_pos * torch.log(probs + 1e-8)
        # For negative targets
        neg_loss = -(1 - self.alpha) * probs ** self.gamma_neg * torch.log(1 - probs + 1e-8)

        loss = torch.where(targets == 1, pos_loss, neg_loss)

        if self.reduction == 'mean':
            return loss.mean()
        elif self.reduction == 'sum':
            return loss.sum()
        else:
            return loss
        
class AsymmetricFocalLossMultiLabel(nn.Module):
    def __init__(self, gamma_pos=2.0, gamma_neg=1.0, alpha=0.75, reduction='mean'):
        super().__init__()
        self.gamma_pos = gamma_pos
        self.gamma_neg = gamma_neg
        self.alpha = alpha
        self.reduction = reduction

    def forward(self, inputs, targets):
        """
        inputs: raw logits (N, C)
        targets: binary labels (N, C)
        """
        probs = torch.sigmoid(inputs)
        targets = targets.float()

        pos_loss = -self.alpha * (1 - probs) ** self.gamma_pos * torch.log(probs + 1e-8)
        neg_loss = -(1 - self.alpha) * probs ** self.gamma_neg * torch.log(1 - probs + 1e-8)

        loss = torch.where(targets == 1, pos_loss, neg_loss)

        if self.reduction == 'mean':
            return loss.mean()
        elif self.reduction == 'sum':
            return loss.sum()
        else:
            return loss

class ECGDataset(Dataset):
    def __init__(self, X, y, transform=None):
        """
        Args:
            X (np.ndarray): ECG signals of shape [N, T, C] or [N, C, T] or object dtype.
            y (np.ndarray): Labels of shape [N,] or [N, 1].
            transform (callable, optional): Optional transform to be applied on a sample.
        """
        self.X = X
        self.y = y
        self.transform = transform
        self.lead_order = ['I', 'II', 'III', 'aVR', 'aVL', 'aVF',
                           'V1', 'V2', 'V3', 'V4', 'V5', 'V6']
        self.n_leads = 12
        self.n_samples = 5000  # Fixed length

    def __len__(self):
        return len(self.X)

    def z_score_normalization(self, x):
        return (x - x.mean()) / (x.std() + 1e-8)

    def __getitem__(self, idx):
        x = self.X[idx]
        y = self.y[idx]

        # Handle NumPy object arrays (from DataFrames or mixed-length sequences)
        if isinstance(x, np.ndarray) and x.dtype == object:
            x = x[()]

        x = np.array(x, dtype=np.float32)  # Enforce float32
        x = np.nan_to_num(x, nan=0.0)      # Replace NaNs with zero

        # x shape can be [T, 12] or [12, T]
        if x.ndim != 2:
            raise ValueError(f"Unexpected shape: {x.shape}")

        # Make sure shape is [12, T]
        if x.shape[1] == self.n_leads:
            x = x.T  # from [T, 12] to [12, T]
        elif x.shape[0] != self.n_leads:
            raise ValueError(f"Expected 12 leads, got shape {x.shape}")

        x = self.z_score_normalization(x)
        
        # Pad or crop to fixed length
        if x.shape[1] < self.n_samples:
            x = F.pad(torch.tensor(x), (0, self.n_samples - x.shape[1]))
        else:
            x = torch.tensor(x[:, :self.n_samples])

        if self.transform:
            x = self.transform(x)

        # Handle label shape
        y = torch.tensor(y, dtype=torch.float32)
        if y.dim() == 0:
            y = y.unsqueeze(0)
        elif y.dim() == 1:
            y = y.unsqueeze(1)

        return x, y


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
    EPOCHS = 25
    BS = 32
    MONITOR_METRIC = "val_AUPRC"
    MONITOR_MODE = "max"
    RMV_BLW = False
    STD_SCALE = True
    NOTCH_FILTER = False
    DEPTH = 3
    USE_RESIDUAL = True
    LR_INIT = 0.001
    KERNEL_SIZE = 60
    PARALLEL_BLOCKS = 4
    BOTTLENECK_SIZE = 32
    NB_FILTERS = 32
    FS = 500
    TASK = "task6"
    LR_SCHEDULE = False

    ECG_SAMPLE_PLOT = 102

    model_str = f"icd10_{FS}foundation{PARALLEL_BLOCKS}_{TASK}_depth_{DEPTH}_bsize_{BS}_lr_schedule_{str(LR_SCHEDULE)}"

    tasks = ["MI"]
    train_name = "icd10_train_ecgs"
    test_name = "icd_10_test_ecgs"
    
    ecg_len = int(FS *10)
    train_path = "./data/processed/" + train_name + "_" + str(FS) + "hz.npy"
    test_path = "./data/processed/" + test_name + "_" + str(FS) + "hz.npy"
    aug="augementation"

    df_dev = read_label_file(args.train_labels)
    df_test = read_label_file(args.test_labels)
    cv_split = read_cv_file(args.cv_files)


    #print(cv_split["Fold_1"]["Train"])
    df_train = df_dev.iloc[cv_split["Fold_1"]["Train"]]
    df_val = df_dev.iloc[cv_split["Fold_1"]["Val"]]


    
    # Set memory limit for GPU
    """
    gpus = tf.config.list_physical_devices('GPU')
    if gpus:
        try:
            tf.config.experimental.set_virtual_device_configuration(
                gpus[0],
                [tf.config.experimental.VirtualDeviceConfiguration(memory_limit=12240)]  # 10 GB, adjust as needed
            )
        except RuntimeError as e:
            print(e)
    """


    if FS == 500:    
        load_ecg(args.data_folder, df_dev["jobID"], FS, name=train_name)
        #load_ecg(args.data_folder, df_test["jobID"], FS, name=test_name)
        jobid = df_dev["jobID"]
        print("lenght job id: ", jobid.shape[0])
        print("lenght unique job id: ", jobid.nunique())

        X_dev = np.load(train_path)
        #X_test = np.load(test_path)
                

        X_train = X_dev[cv_split["Fold_1"]["Train"]]
        X_val = X_dev[cv_split["Fold_1"]["Val"]]
        jobid_train = jobid[cv_split["Fold_1"]["Train"]]
        jobid_val = jobid[cv_split["Fold_1"]["Val"]]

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

        if RMV_BLW == True:
            print("Removing baseline wander..")
            X_train = remove_baseline_wander(X_train, fs = FS)
            X_val = remove_baseline_wander(X_val, fs = FS)
            plot_12_lead_ecg(X_train[ECG_SAMPLE_PLOT,:,:], sampling_rate=FS, description="baseline_removal")
        
        if NOTCH_FILTER == True:
            print("Applying notch filter..")
            X_train = notch_filter(X_train)
            X_val = notch_filter(X_val)
            plot_12_lead_ecg(X_train[ECG_SAMPLE_PLOT,:,:], sampling_rate=FS, description="notch_filter")

        if STD_SCALE == True:
            print("Applying standard scaler..")
            X_train = scale_pr_patient_pr_lead(X_train)
            X_val = scale_pr_patient_pr_lead(X_val)
            #X_train, X_val = scale_signals(X_train, X_val, "./models/scaler/" + model_str)
            plot_12_lead_ecg(X_train[ECG_SAMPLE_PLOT,:,:], sampling_rate=FS, description="std_scale")



        y_train = df_train["label"]
        y_val = df_val["label"]
        y_val_unprocessed_labels = y_val.copy()
        y_val_unprocessed_labels =y_val_unprocessed_labels.reset_index()
        #y_val_info = df_val[["checked_bangin","Indikasjon"]].reset_index()
        #print("y_val_info:", y_val_info.shape)
        #y_test = df_test["label"]

        print("y_train:", y_train)
        print("y_val:", y_val)

        #y_train = preprocess_labels(y_train, TASK)
        #y_val = preprocess_labels(y_val, TASK)
        #y_test = preprocess_labels(y_test, TASK)

        #X_train = process_ecg_signals(X_train,name="train")
        #X_val = process_ecg_signals(X_val, name="val")
        #plot_12_lead_ecg(X_train[ECG_SAMPLE_PLOT,:,:], sampling_rate=FS, description="signal_quality_check")
        

        #X_train, y_train = exclude_flat_ecgs(X_train, y_train)
        #X_val, y_val = exclude_flat_ecgs(X_val, y_val)        


        #X_train = scale_all_signals(X_train)
        #X_val = scale_all_signals(X_val)
        #plot_12_lead_ecg(X_train[ECG_SAMPLE_PLOT,:,:], sampling_rate=FS, description="after_preprocessing")
        #X_train, X_val = preprocess_signals(X_train, X_val)
     
        if TASK == "task5":
            y_train = tf.keras.utils.to_categorical(y_train)
            y_val = tf.keras.utils.to_categorical(y_val)
            #y_test = tf.keras.utils.to_categorical(y_test)
        
        print(X_train.shape)
        print(y_train.shape)
        
        print("Klasser trening :",np.unique(y_train, return_counts=True))
        print("Klasser validering :",np.unique(y_val, return_counts=True))
        #print("Klasser test :",np.unique(y_test, return_counts=True))

        my_callbacks = []
        csv_logger = tf.keras.callbacks.CSVLogger("./reports/logs/" + model_str + ".csv")
        my_callbacks.append(csv_logger)



        if len(y_train.shape) == 1:
            num_classes = 1
        else:
           num_classes = y_train.shape[1]


        checkpoint_filepath = f'./temp_train/'
        os.makedirs(checkpoint_filepath, exist_ok=True)
        checkpoint_filepath += 'model.weights.h5'

        checkpoint_callback = tf.keras.callbacks.ModelCheckpoint(
            filepath=checkpoint_filepath,
            save_best_only=True,
            monitor=MONITOR_METRIC,
            mode=MONITOR_MODE,
            save_weights_only=True
        )
        my_callbacks.append(checkpoint_callback)

        if LR_SCHEDULE == True:
            lr_scheduler = tf.keras.callbacks.LearningRateScheduler(scheduler, verbose=1)

            my_callbacks.append(lr_scheduler)
    
        num_classes = 1
        y_train = np.asarray(y_train)
        y_train = np.expand_dims(y_train, 1)
        y_val = np.expand_dims(y_val, 1)
        gpu_id = 0
        batch_size = 32
        lr = 1e-3
        weight_decay = 1e-5
        early_stop_lr = 1e-5
        Epochs = 3
        saved_dir = './eval/'
        os.makedirs('./eval/', exist_ok=True)

        device = torch.device('cuda:0')

        n_classes = y_train.shape[1]

        #ECGdataset = LVEF_12lead_cls_Dataset()
        pth = './12_lead_ECGFounder.pth'
        model = ft_12lead_ECGFounder(device, pth, n_classes,linear_prob=False)


        train_dataset = ECGDataset(X_train, y_train)

        trainloader = DataLoader(
            train_dataset,
            batch_size=32,
            shuffle=True,
            num_workers=0  # 🔥 Important to avoid fork + JAX issue
        )

        val_dataset = ECGDataset(X_val, y_val)

        valloader = DataLoader(
            val_dataset,
            batch_size=32,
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



        # Example DataLoader usage
        #trainloader = DataLoader((X_train,y_train), batch_size=32,num_workers=1, shuffle=True)
        #valloader = DataLoader((X_val,y_val), batch_size=32,num_workers=1, shuffle=False)
        #testloader = DataLoader((X_test,y_test), batch_size=32,num_workers=1, shuffle=False)

        # linear classificaion  ->  linear_prob=True
        # full fine-tuning  ->  linear_prob=False

        #criterion = nn.BCEWithLogitsLoss()
        criterion = AsymmetricFocalLossMultiLabel(gamma_pos=1.00, gamma_neg=1.0, alpha=0.5)

        #optimizer = optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
        optimizer = AdamMuon(model.parameters(), lr=lr)
        scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=10, factor=0.1, mode='max', verbose=True)

        ### train model
        best_val_auroc = 0.
        step = 0
        current_lr = lr
        all_res = []
        pos_neg_counts = {}
        total_steps_per_epoch = len(trainloader)
        eval_steps = total_steps_per_epoch

        for epoch in range(Epochs):
            ### train
            for batch in tqdm(trainloader,desc='Training'):
                input_x, input_y = tuple(t.to(device) for t in batch)
                input_y = input_y.squeeze(-1)  # My fix
                outputs = model(input_x)
                loss = criterion(outputs, input_y)
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                step += 1

                if step % eval_steps == 0:

                    # val
                    model.eval()
                    prog_iter_val = tqdm(valloader, desc="Validation", leave=True)
                    all_gt = []
                    all_pred_prob = []
                    with torch.no_grad():
                        for batch_idx, batch in enumerate(prog_iter_val):
                            input_x, input_y = tuple(t.to(device) for t in batch)
                            input_y = input_y.squeeze(-1)  # FIX HERE
                            logits = model(input_x)
                            pred = torch.sigmoid(logits)
                            all_pred_prob.append(pred.cpu().data.numpy())
                            all_gt.append(input_y.cpu().data.numpy())
                    all_pred_prob = np.concatenate(all_pred_prob)
                    all_gt = np.concatenate(all_gt)
                    all_gt = np.array(all_gt)
                    res_val, res_val_auroc, res_test_sens, res_test_spec, res_test_f1, res_test_auprc, thre = binary_eval_with_dynamic_thresh(all_gt, all_pred_prob)
                    val_auroc = res_val
                    print('Epoch {} step {}, val: {:.4f},'.format(epoch, step, res_val))
                    print("Val auroc:")
                    print(res_val_auroc)
                    print("Val AUPRC:")
                    print(res_test_auprc)
                    """
                    # test
                    model.eval()
                    prog_iter_test = tqdm(testloader, desc="Testing", leave=True)
                    all_gt = []
                    all_pred_prob = []
                    with torch.no_grad():
                        for batch_idx, batch in enumerate(prog_iter_test):
                            input_x, input_y = tuple(t.to(device) for t in batch)
                            input_y = input_y.squeeze(-1)  # FIX HERE
                            logits = model(input_x)
                            pred = torch.sigmoid(logits)
                            all_pred_prob.append(pred.cpu().data.numpy())
                            all_gt.append(input_y.cpu().data.numpy())
                    all_pred_prob = np.concatenate(all_pred_prob)
                    all_gt = np.concatenate(all_gt)
                    all_gt = np.array(all_gt)
                    res_test, res_test_auroc, res_test_sens, res_test_spec, res_test_f1, res_test_auprc, thre = binary_eval_with_dynamic_thresh(all_gt, all_pred_prob)
                    
                    print('Epoch {} step {}, val: {:.4f}, test: {:.4f} '.format(epoch, step, res_val, res_test))
                    """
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
                            'val_auroc': val_auroc,
                        }, saved_dir)
                    current_lr = optimizer.param_groups[0]['lr']
                    #all_res.append(list(res_test_auroc))
                    if len(tasks) > 1:
                        for i, task in enumerate(tasks):
                        #pos_count = test_df[task].sum()
                        #neg_count = len(test_df) - pos_count
                            #all_res.append([task, res_test_auroc[i], res_test_sens[i], res_test_spec[i], res_test_f1[i], res_test_auprc[i], thre[i]])
                            all_res.append([task, res_test_sens[i], res_test_spec[i], res_test_f1[i], res_test_auprc[i], thre[i]])
                    else:
                        #all_res.append([task, res_test_auroc, res_test_sens, res_test_spec, res_test_f1, res_test_auprc, thre])
                        all_res.append([tasks[0], res_val_auroc, res_test_sens, res_test_spec, res_test_f1, res_test_auprc, thre])
                        
                    #columns = ['Field_ID', 'AUROC', 'sensitivity', 'specificity', 'f1', 'auprc', 'thre']
                    columns = ['Field_ID', 'AUROC', 'sensitivity', 'specificity', 'f1', 'auprc', 'thre']
                    
                    
                    df = pd.DataFrame(all_res, columns=columns)
                    
                    df.to_csv(os.path.join(saved_dir, f'res.csv'), index=False, float_format='%.5f')
                    
                    scheduler.step(val_auroc)
                    ### early stop
                    current_lr = optimizer.param_groups[0]['lr']
                    if current_lr < early_stop_lr:
                        print("Early stop")
                        exit()
                        
                    model.train() # set back to train
        model.eval()
        prog_iter_val = tqdm(valloader, desc="Validation", leave=True)
        all_gt = []
        all_pred_prob = []
        with torch.no_grad():
            for batch_idx, batch in enumerate(prog_iter_val):
                input_x, input_y = tuple(t.to(device) for t in batch)
                input_y = input_y.squeeze(-1)  # FIX HERE
                logits = model(input_x)
                pred = torch.sigmoid(logits)
                all_pred_prob.append(pred.cpu().data.numpy())
                all_gt.append(input_y.cpu().data.numpy())
        all_pred_prob = np.concatenate(all_pred_prob)
        all_gt = np.concatenate(all_gt)
        all_gt = np.array(all_gt)
        res_val, res_val_auroc, res_test_sens, res_test_spec, res_test_f1, res_test_auprc, thre = binary_eval_with_dynamic_thresh(all_gt, all_pred_prob)
        val_auroc = res_val
        print('val: {:.4f},'.format(res_val))
        print("Val auroc:")
        print(res_val_auroc)
        print("Val AUPRC:")
        print(res_test_auprc)


        

if __name__ == '__main__':
    run(get_parser().parse_args(sys.argv[1:]))
