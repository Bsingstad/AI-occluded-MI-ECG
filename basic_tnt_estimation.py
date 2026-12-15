import argparse
import sys
import os
import gc
import glob
import shutil
import random
import math

import numpy as np
import pandas as pd
from tqdm import tqdm
import psutil
import optuna

from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from scipy.stats import pearsonr

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from src.models.optimizers import *
from src.models.foundation_model import (
    ft_12lead_ECGFounder,
    save_reg_checkpoint,
)

from src.data.ecg.preprocess import (
    read_label_file,
    inclusion_exclusion_new,
)
from src.data.ecg.load_data import (
    load_ecg,
    read_cv_file,
    ECGDataset,
)
from src.data.ecg.augmentation import (
    scale_pr_patient_pr_lead,
    minmax_scale_pr_patient_pr_lead,
    remove_baseline_wander,
    lowpass_filter,
    notch_filter,
)
SEED = 1
np.random.seed(SEED)
random.seed(SEED)
torch.manual_seed(SEED)
torch.cuda.manual_seed(SEED)

import wandb

os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'  # Suppress TF warnings

# Parse arguments.
def get_parser():
    description = 'Train model(s).'
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument('-l', '--train_labels', type=str, required=True)
    parser.add_argument('-t', '--test_labels', type=str, required=True)
    parser.add_argument('-c', '--cv_files', type=str, required=True)
    parser.add_argument('-d', '--data_folder', type=str, required=True)
    return parser

def evaluate_regression(model, dataloader, device):
    model.eval()
    all_gt, all_pred = [], []
    with torch.no_grad():
        for batch in tqdm(dataloader, desc="Validation", leave=True):
            input_x, input_y = tuple(t.to(device) for t in batch)
            input_y = input_y.reshape(-1)
            pred = model(input_x).reshape(-1)
            all_pred.append(pred.cpu().numpy())
            all_gt.append(input_y.cpu().numpy())
    return np.concatenate(all_gt), np.concatenate(all_pred)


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


OPTUNA_STUDY_NAME = "tnt_estimation_optuna"
OPTUNA_STORAGE    = "sqlite:///tnt_estimation_optuna.db"
TARGET_COL        = "troponin_max"


# Run the code.
def run(args):

    print("Free mem: ", psutil.virtual_memory())
    EPOCHS = 6
    BATCH_SIZE = 32
    RMV_BLW = True
    LOW_PASS = True
    STD_SCALE = False
    NOTCH_FILTER = True
    MINMAX_SCALE = False
    FS = 500
    TASK = "task6"
    DATASET_DATE = "2026-02-16"
    HUBER_DELTA = 1.0  # residual (log1p units) beyond which Huber switches to L1
    device = torch.device('cuda:0')
    saved_dir = './eval/'
    os.makedirs(saved_dir, exist_ok=True)

    # ── Load metadata once ────────────────────────────────────────────────────
    df_dev = read_label_file(args.train_labels)
    cv_split = read_cv_file(args.cv_files)
    fold_names = sorted([f for f in cv_split.keys() if f.startswith("Fold_")])
    jobid = np.asarray(df_dev["jobID"])

    # ── Hyperparameter search via Optuna ──────────────────────────────────────
    def objective(trial):
        LEARNING_RATE = trial.suggest_float("learning_rate", 1e-5, 1e-2, log=True)

        wandb.init(project="AIECG-MI", reinit=True)

        wandb.config.update({
            "Epochs": EPOCHS, "Batch size": BATCH_SIZE,
            "Remove baseline wander": RMV_BLW, "Notch filter": NOTCH_FILTER,
            "Lowpass filter": LOW_PASS, "MinMaxScaling": MINMAX_SCALE,
            "Sampling frequency": FS, "Dataset date": DATASET_DATE, "Task": TASK,
            "Target": TARGET_COL, "Learning rate": LEARNING_RATE,
            "Loss": f"HuberLoss(delta={HUBER_DELTA})",
        }, allow_val_change=True)

        fold_metrics = {}

        for fold in fold_names:
            print(f"\n=== Training on {fold} ===")
            # Make sure no stale checkpoint from an earlier run/fold/trial is
            # sitting here -- the glob below would otherwise pick it up.
            shutil.rmtree(saved_dir, ignore_errors=True)
            os.makedirs(saved_dir, exist_ok=True)

            train_name = f"train_ecgs_{fold}"
            train_path = f"./data/processed/{train_name}_{FS}hz.npy"
            _ = load_ecg(args.data_folder, df_dev["jobID"], FS, name=train_name)
            X_dev = np.load(train_path)
            print(f"  Loaded: {X_dev.shape}, free mem: {psutil.virtual_memory().available / 1e9:.1f} GB")
            #continue
            if RMV_BLW:
                X_dev = remove_baseline_wander(X_dev, fs=FS)
            if LOW_PASS:
                X_dev = lowpass_filter(X_dev)
            if NOTCH_FILTER:
                X_dev = notch_filter(X_dev)
            if STD_SCALE:
                X_dev = scale_pr_patient_pr_lead(X_dev)
            if MINMAX_SCALE:
                X_dev = minmax_scale_pr_patient_pr_lead(X_dev)

            n = len(X_dev)
            train_idx = np.array([i for i in cv_split[fold]["Train"] if i < n])
            val_idx   = np.array([i for i in cv_split[fold]["Val"]   if i < n])

            df_train    = df_dev.iloc[train_idx]
            df_val      = df_dev.iloc[val_idx]
            jobid_train = jobid[train_idx]
            jobid_val   = jobid[val_idx]

            X_train = X_dev[train_idx]
            X_val   = X_dev[val_idx]
            del X_dev
            gc.collect()

            X_train, jobid_train, df_train = inclusion_exclusion_new(X_train, jobid_train, df_train, TASK)
            X_val,   jobid_val,   df_val   = inclusion_exclusion_new(X_val,   jobid_val,   df_val,   TASK)

            # Drop rows without a troponin_max value -- can't train/evaluate without it.
            train_mask = pd.to_numeric(df_train[TARGET_COL], errors="coerce").notna().to_numpy()
            val_mask   = pd.to_numeric(df_val[TARGET_COL],   errors="coerce").notna().to_numpy()
            X_train, df_train = X_train[train_mask], df_train[train_mask]
            X_val,   df_val   = X_val[val_mask],     df_val[val_mask]

            # log1p-transform: raw troponin_max is heavily right-skewed and spans
            # orders of magnitude, which overflows to NaN under MSE + fp16 autocast.
            y_train = np.log1p(df_train[TARGET_COL].to_numpy(dtype="float32")).reshape(-1, 1)
            y_val   = np.log1p(df_val[TARGET_COL].to_numpy(dtype="float32")).reshape(-1, 1)

            n_classes = y_train.shape[1]  # 1 (single regression target)

            print(f"  Train log1p(troponin_max): mean={y_train.mean():.3f} std={y_train.std():.3f}")
            print(f"  Val   log1p(troponin_max): mean={y_val.mean():.3f} std={y_val.std():.3f}")

            pth = './12_lead_ECGFounder.pth'
            model = ft_12lead_ECGFounder(device, pth, n_classes, linear_prob=True)

            train_dataset = ECGDataset(X_train, y_train)
            trainloader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True,  num_workers=4, pin_memory=True)
            val_dataset  = ECGDataset(X_val,   y_val)
            valloader    = DataLoader(val_dataset,   batch_size=BATCH_SIZE, shuffle=False, num_workers=4, pin_memory=True)

            # Huber / SmoothL1: quadratic for |residual| < delta, linear beyond.
            # Robust to the extreme right tail of troponin_max that otherwise
            # dominates the MSE gradient (and blows up under fp16 autocast).
            criterion = nn.HuberLoss(delta=HUBER_DELTA)
            scaler = torch.cuda.amp.GradScaler()

            WARMUP_EPOCHS = 3
            LR_WARMUP    = 1e-2
            LR_MAX       = LEARNING_RATE   # cosine start after warmup (Optuna-tuned)
            LR_MIN       = 1e-6            # cosine end

            # Unfreeze groups: last backbone stage → first, then stem
            n_backbone_stages = len(model.stage_list)
            unfreeze_groups = [
                [f"stage_list.{i}"]
                for i in range(n_backbone_stages - 1, -1, -1)
            ] + [["first_conv", "first_bn", "first_activation"]]
            total_unfreeze_stages = len(unfreeze_groups)

            best_val_mae = float("inf")
            step = 0
            total_steps_per_epoch = len(trainloader)
            eval_steps = total_steps_per_epoch

            def _abort_trial(msg):
                """Release this fold's GPU/CPU resources, then prune the trial."""
                print(f"  Aborting trial: {msg}")
                model.to("cpu")
                del model, optimizer, criterion, scaler
                del train_dataset, val_dataset, trainloader, valloader
                del X_train, X_val
                torch.cuda.empty_cache()
                gc.collect()
                shutil.rmtree(saved_dir, ignore_errors=True)
                os.makedirs(saved_dir, exist_ok=True)
                wandb.finish()
                raise optuna.TrialPruned(msg)

            def _run_epoch(epoch_desc, epoch_idx):
                nonlocal step, best_val_mae
                model.train()
                for batch in tqdm(trainloader, desc=epoch_desc):
                    input_x, input_y = tuple(t.to(device) for t in batch)
                    input_y = input_y.reshape(-1)
                    optimizer.zero_grad()
                    with torch.cuda.amp.autocast():
                        outputs = model(input_x).reshape(-1)
                        loss = criterion(outputs, input_y)

                    if not torch.isfinite(loss):
                        _abort_trial(f"Non-finite loss at step {step}: {loss.item()}")

                    scaler.scale(loss).backward()
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                    scaler.step(optimizer)
                    scaler.update()
                    step += 1

                    if step % eval_steps == 0:
                        print(f'{epoch_desc} step {step}')
                        gt, pred = evaluate_regression(model, valloader, device)
                        if not (np.isfinite(gt).all() and np.isfinite(pred).all()):
                            _abort_trial(f"Non-finite prediction at step {step}")
                        val_mse = float(mean_squared_error(gt, pred))
                        val_mae = float(mean_absolute_error(gt, pred))
                        val_r2  = float(r2_score(gt, pred))
                        print(f'  val MSE={val_mse:.4f}  MAE={val_mae:.4f}  R2={val_r2:.4f}')
                        wandb.log({
                            "val_MSE_epoch_history": val_mse,
                            "val_MAE_epoch_history": val_mae,
                            "val_R2_epoch_history":  val_r2,
                        }, step=step)

                        if val_mae < best_val_mae:
                            best_val_mae = val_mae
                            print('==> Saving a new val best!')
                            save_reg_checkpoint({
                                'epoch': epoch_idx, 'step': step,
                                'state_dict': model.state_dict(),
                                'optimizer': optimizer.state_dict(),
                                'mae': val_mae,
                            }, saved_dir)
                        model.train()

            # ── Phase 1: warmup (head only) ───────────────────────────────────
            for param in model.parameters():
                param.requires_grad = False
            for param in model.dense.parameters():
                param.requires_grad = True

            optimizer = AdamMuon(model.parameters(), lr=LR_WARMUP)
            print(f"\n--- Warmup ({WARMUP_EPOCHS} epochs, lr={LR_WARMUP}) ---")
            print_trainable_params(model)

            for epoch in range(WARMUP_EPOCHS):
                _run_epoch(f'Warmup epoch {epoch+1}/{WARMUP_EPOCHS}', epoch)

            # ── Phase 2: gradual unfreeze with cosine LR decay ────────────────
            global_epoch = WARMUP_EPOCHS
            for group_idx, group_keys in enumerate(unfreeze_groups):
                cos_lr = LR_MIN + 0.5 * (LR_MAX - LR_MIN) * (
                    1 + math.cos(math.pi * group_idx / total_unfreeze_stages)
                )
                for name, param in model.named_parameters():
                    if any(k in name for k in group_keys):
                        param.requires_grad = True

                optimizer = AdamMuon(model.parameters(), lr=cos_lr)
                print(f"\n--- Unfreeze stage {group_idx+1}/{total_unfreeze_stages}: {group_keys}, lr={cos_lr:.2e} ---")
                print_trainable_params(model)

                _run_epoch(f'Unfreeze {group_idx+1}/{total_unfreeze_stages}', global_epoch)
                global_epoch += 1

            # Load best saved checkpoint before final evaluation
            ckpt_files = sorted(glob.glob(os.path.join(saved_dir, "checkpoint_*.pth")))
            if ckpt_files:
                best_ckpt = ckpt_files[-1]
                print(f"Loading best checkpoint: {best_ckpt}")
                model.load_state_dict(torch.load(best_ckpt, map_location=device)["state_dict"])

            model.to(device)
            model.eval()
            gt, pred = evaluate_regression(model, valloader, device)
            if not (np.isfinite(gt).all() and np.isfinite(pred).all()):
                _abort_trial(f"Non-finite prediction in final eval for {fold}")

            per_fold = {
                "MAE":      float(mean_absolute_error(gt, pred)),
                "RMSE":     float(np.sqrt(mean_squared_error(gt, pred))),
                "R2":       float(r2_score(gt, pred)),
                "PearsonR": float(pearsonr(gt, pred)[0]),
            }
            wandb.log({f"{fold}/{k}": v for k, v in per_fold.items()})
            for k, v in per_fold.items():
                fold_metrics.setdefault(k, []).append(v)

            model.to("cpu")
            del model, optimizer, criterion, scaler
            del train_dataset, val_dataset, trainloader, valloader
            del gt, pred, X_train, X_val
            torch.cuda.empty_cache()
            gc.collect()
            shutil.rmtree(saved_dir, ignore_errors=True)
            os.makedirs(saved_dir, exist_ok=True)

        # Log mean ± std across folds for this trial
        wandb.log({f"mean/{k}": float(np.mean(v)) for k, v in fold_metrics.items()})
        wandb.log({f"std/{k}":  float(np.std(v))  for k, v in fold_metrics.items()})
        mean_mae = float(np.mean(fold_metrics["MAE"]))
        wandb.finish()

        return mean_mae

    study = optuna.create_study(
        study_name=OPTUNA_STUDY_NAME,
        storage=OPTUNA_STORAGE,
        direction="minimize",
        load_if_exists=True,
    )
    study.optimize(objective, n_trials=40)


if __name__ == '__main__':
    run(get_parser().parse_args(sys.argv[1:]))
