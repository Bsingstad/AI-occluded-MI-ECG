import argparse
import gc
import sys
import os
import shutil
import json
import random

import time
import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from matplotlib import pyplot as plt  # keep only one alias
from tqdm import tqdm
import psutil

import tensorflow as tf

from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    roc_curve,
    auc,
)



from src.models.utils import get_best_hyperparameters
from src.models.model import (
    build_inception_model,
    build_convNeXt_model,
    #build_xresnet101,
)
from src.models.model_new import *
from src.models.optimizers import *
from src.models.losses import (
    AsymmetricFocalLoss_tensorflow
)
from src.models.foundation_model import (
    binary_eval_with_dynamic_thresh
)

from src.data.ecg.preprocess import (
    read_label_file,
    inclusion_exclusion_new,
    preprocess_labels,

)
from src.data.ecg.load_data import (
    load_ecg,
    read_cv_file
)
from src.data.ecg.augmentation import (
    scale_pr_patient_pr_lead,
    minmax_scale_pr_patient_pr_lead,
    lowpass_filter,
    remove_baseline_wander,
    notch_filter,
)

SEED = 1
np.random.seed(SEED)
random.seed(SEED)
torch.manual_seed(SEED)
torch.cuda.manual_seed(SEED)

import wandb

os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'  # Suppress TF warnings


class MuonKeras(tf.keras.optimizers.legacy.Optimizer):
    """
    Muon optimizer for Keras/TensorFlow.

    Matrix parameters (ndim >= 2): SGD with Nesterov momentum followed by
    Newton-Schulz orthogonalisation of the update direction.
    Vector / scalar parameters (ndim < 2): plain Adam (biases, BN scales, etc.)

    Reference: Keller Jordan et al., "Muon: An Optimizer for Hidden Layers"
    """

    def __init__(
        self,
        learning_rate: float = 0.02,
        momentum: float = 0.95,
        ns_steps: int = 5,
        adam_lr: float = 3e-4,
        adam_beta1: float = 0.95,
        adam_beta2: float = 0.95,
        adam_eps: float = 1e-8,
        name: str = "Muon",
        **kwargs,
    ):
        super().__init__(name=name, **kwargs)
        self._set_hyper("learning_rate", learning_rate)
        self.momentum   = momentum
        self.ns_steps   = ns_steps
        self.adam_lr    = adam_lr
        self.adam_beta1 = adam_beta1
        self.adam_beta2 = adam_beta2
        self.adam_eps   = adam_eps

    def _create_slots(self, var_list):
        for var in var_list:
            self.add_slot(var, "momentum")
            self.add_slot(var, "adam_m")
            self.add_slot(var, "adam_v")

    @staticmethod
    def _zeropower_newtonschulz(G, steps: int):
        transposed = G.shape[0] < G.shape[1]
        if transposed:
            G = tf.transpose(G)
        X = G / (tf.norm(G) + 1e-7)
        a, b, c = 3.4445, -4.7750, 2.0315
        for _ in range(steps):
            A = X @ tf.transpose(X)
            X = a * X + b * (A @ X) + c * (A @ (A @ X))
        if transposed:
            X = tf.transpose(X)
        return X

    def _resource_apply_dense(self, grad, var, apply_state=None):  # noqa: ARG002
        lr   = tf.cast(self._get_hyper("learning_rate"), var.dtype)
        step = tf.cast(self.iterations + 1, var.dtype)

        if len(var.shape) >= 2:
            # ── Muon path: Nesterov + Newton-Schulz orthogonalisation ──────
            mu  = tf.cast(self.momentum, var.dtype)
            buf = self.get_slot(var, "momentum")
            buf_update = buf.assign(mu * buf + grad)
            g = grad + mu * buf_update              # Nesterov

            orig_shape = tf.shape(grad)
            g2 = tf.reshape(g, [orig_shape[0], -1])
            g2 = self._zeropower_newtonschulz(g2, self.ns_steps)
            n, m = tf.shape(g2)[0], tf.shape(g2)[1]
            g2 = g2 * tf.math.sqrt(tf.cast(tf.maximum(n, m), g2.dtype))
            g  = tf.reshape(g2, orig_shape)
            return var.assign_sub(lr * g)
        else:
            # ── Adam path for 1-D params (biases, BN) ─────────────────────
            b1  = tf.cast(self.adam_beta1, var.dtype)
            b2  = tf.cast(self.adam_beta2, var.dtype)
            eps = tf.cast(self.adam_eps,   var.dtype)
            alr = tf.cast(self.adam_lr,    var.dtype)
            mv  = self.get_slot(var, "adam_m")
            vv  = self.get_slot(var, "adam_v")
            mv.assign(b1 * mv + (1.0 - b1) * grad)
            vv.assign(b2 * vv + (1.0 - b2) * tf.square(grad))
            m_hat = mv / (1.0 - tf.pow(b1, step))
            v_hat = vv / (1.0 - tf.pow(b2, step))
            return var.assign_sub(alr * m_hat / (tf.sqrt(v_hat) + eps))

    def _resource_apply_sparse(self, grad, var, indices, apply_state=None):  # noqa: ARG002
        raise NotImplementedError("MuonKeras does not support sparse gradients")

    def get_config(self):
        cfg = super().get_config()
        cfg.update({
            "learning_rate": self._serialize_hyperparameter("learning_rate"),
            "momentum":      self.momentum,
            "ns_steps":      self.ns_steps,
            "adam_lr":       self.adam_lr,
            "adam_beta1":    self.adam_beta1,
            "adam_beta2":    self.adam_beta2,
            "adam_eps":      self.adam_eps,
        })
        return cfg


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

def run(args):

    print("Free mem: ", psutil.virtual_memory())
    # hyperparams (you had these earlier; kept for sweep loops)
    EPOCHS = 15
    BATCH_SIZE = 32
    LEARNING_RATE = 1e-3
    RMV_BLW = True
    LOW_PASS = True
    STD_SCALE = False
    NOTCH_FILTER = True
    MINMAX_SCALE = False
    FS = 500
    TIME = 10
    ECG_LEN = int(FS * 10)
    TASK = "task6"
    GAMMA_POSITIVE = 1.0
    GAMMA_NEGATIVE = 1.0
    ALPHA = 0.5
    ECG_SAMPLE_PLOT = 102
    DATASET_DATE = "2026-04-17"

    # Load metadata once, outside all sweep loops
    df_dev = read_label_file(args.train_labels)
    cv_split = read_cv_file(args.cv_files)
    fold_names = sorted([f for f in cv_split.keys() if f.startswith("Fold_")])

    # Hyperparameter sweep loops (kept)
    for learning_rate in [0.001, 0.01, 0.1]:
        for alpha in [0.5, 0.4, 0.6]:
            for gamma_neg in [1.0, 0.5, 2.0]:
                for gamma_pos in [1.0, 2.0, 0.5]:
                    LEARNING_RATE = learning_rate
                    GAMMA_POSITIVE = gamma_pos
                    GAMMA_NEGATIVE = gamma_neg
                    ALPHA = alpha

                    params = {
                        "Epochs": EPOCHS,
                        "Batch size": BATCH_SIZE,
                        "Learning rate": LEARNING_RATE,
                        "Remove baseline wander": RMV_BLW,
                        "Notch filter": NOTCH_FILTER,
                        "MinMaxScaling": MINMAX_SCALE,
                        "Sampling frequency": FS,
                        "Dataset date": DATASET_DATE,
                        "Task": TASK,
                    }
                    loss_params = {
                        "Loss": "BinaryFocalCrossentropy",
                        "Gamma_positive": GAMMA_POSITIVE,
                        "Gamma_negative": GAMMA_NEGATIVE,
                        "Alpha": ALPHA,
                    }
                    wandb.init(
                        project="AIECG-MI",
                        config={**params, **loss_params},
                    )

                    for fold in fold_names:
                        print(f"\n=== Training on {fold} ===")

                        train_name = "train_ecgs_" + fold
                        test_name = "test_ecgs_" + fold
                        train_path = "./data/processed/" + train_name + "_" + str(FS) + "hz.npy"
                        test_path = "./data/processed/" + test_name + "_" + str(FS) + "hz.npy"

                        df_train = df_dev.iloc[cv_split[fold]["Train"]]
                        df_val = df_dev.iloc[cv_split[fold]["Val"]]

                        # ensure raw files exist (you call load_ecg - keep using it)
                        data = load_ecg(args.data_folder, df_dev["jobID"], FS, name=train_name)
                        jobid = df_dev["jobID"]
                        print("length job id: ", jobid.shape[0])
                        print("length unique job id: ", jobid.nunique())

                        X_dev = np.load(train_path)
                        n = len(X_dev)
                        train_idx = np.array([i for i in cv_split[fold]["Train"] if i < n])
                        val_idx   = np.array([i for i in cv_split[fold]["Val"]   if i < n])
                        df_train = df_dev.iloc[train_idx]
                        df_val   = df_dev.iloc[val_idx]
                        X_train = X_dev[train_idx].copy()
                        X_val = X_dev[val_idx].copy()
                        jobid_train = np.asarray(jobid.iloc[train_idx])
                        jobid_val = np.asarray(jobid.iloc[val_idx])
                        del X_dev
                        gc.collect()

                        print(f"Total number of ECGs in train set: {X_train.shape[0]}")
                        print(f"Total number of ECGs in val set: {X_val.shape[0]}")

                        # Apply inclusion/exclusion (keeps your original logic)
                        X_train, jobid_train, df_train = inclusion_exclusion_new(X_train, jobid_train, df_train, TASK)
                        X_val, jobid_val, df_val = inclusion_exclusion_new(X_val, jobid_val, df_val, TASK)

                        print(f"Total number of ECGs in train set (after exclusions): {X_train.shape[0]}")
                        print(f"Total number of ECGs in val set (after exclusions): {X_val.shape[0]}")

                        # Preprocessing options
                        if RMV_BLW:
                            print("Removing baseline wander..")
                            X_train = remove_baseline_wander(X_train, fs=FS)
                            X_val = remove_baseline_wander(X_val, fs=FS)

                        if LOW_PASS == True:
                            print("Applying low pass filter..")
                            X_train = lowpass_filter(X_train)
                            X_val = lowpass_filter(X_val)
                        if NOTCH_FILTER:
                            print("Applying notch filter..")
                            X_train = notch_filter(X_train)
                            X_val = notch_filter(X_val)

                        if STD_SCALE:
                            print("Applying standard scaler..")
                            X_train = scale_pr_patient_pr_lead(X_train)
                            X_val = scale_pr_patient_pr_lead(X_val)

                        if MINMAX_SCALE:
                            print("Applying MinMax scaler..")
                            X_train = minmax_scale_pr_patient_pr_lead(X_train)
                            X_val = minmax_scale_pr_patient_pr_lead(X_val)

                        # Labels
                        y_train = df_train["label"].to_numpy()
                        y_val = df_val["label"].to_numpy()
                        y_val_unprocessed_labels = y_val.copy()
                        y_val_unprocessed_labels = pd.Series(y_val_unprocessed_labels).reset_index(drop=True)
                        y_val_info = df_val[["checked_bangin", "Indikasjon"]].reset_index(drop=True)
                        print("y_val_info:", y_val_info.shape)

                        y_train = preprocess_labels(y_train, TASK)
                        y_val = preprocess_labels(y_val, TASK)

                        # If TASK==task5 you used categorical; keep that behavior
                        if TASK == "task5":
                            y_train = tf.keras.utils.to_categorical(y_train)
                            y_val = tf.keras.utils.to_categorical(y_val)

                        # Ensure TF-friendly shapes: (N, L, 12)
                        # Detect channel-order and transpose if needed:
                        # common possibilities: (N, 12, L) or (N, L, 12)
                        if X_train.ndim == 3:
                            # if second dim is 12 → channel-first
                            if X_train.shape[1] == 12 and X_train.shape[2] == ECG_LEN:
                                # (N,12,L) -> (N,L,12)
                                X_train = np.transpose(X_train, (0, 2, 1))
                                X_val = np.transpose(X_val, (0, 2, 1))
                                print("Transposed (N,12,L) -> (N,L,12) to match TF input")
                            # else if shape already (N, L, 12) ensure length matches ECG_LEN
                            elif X_train.shape[1] == ECG_LEN and X_train.shape[2] == 12:
                                pass  # OK
                            else:
                                print(f"Warning: unexpected ECG shape {X_train.shape}; adjust input_shape accordingly")

                        print("X_train.shape:", X_train.shape)
                        print("y_train.shape before reshaping:", np.shape(y_train))
                        # Force y to shape (N,1) for binary tasks (unless one-hot)
                        if TASK != "task5":
                            y_train = np.asarray(y_train).reshape(-1, 1).astype("float32")
                            y_val = np.asarray(y_val).reshape(-1, 1).astype("float32")
                        else:
                            y_train = np.asarray(y_train).astype("float32")
                            y_val = np.asarray(y_val).astype("float32")

                        print("Klasser trening :", np.unique(y_train, return_counts=True))
                        print("Klasser validering :", np.unique(y_val, return_counts=True))

                        # ---------- Build TF model ----------
                        # Map your variable names to the build_inception_model args
                        ecg_len = X_train.shape[1]
                        num_classes = y_train.shape[1] if y_train.ndim == 2 else 1
                        USE_RESIDUAL = True
                        DEPTH = 6
                        LR_INIT = LEARNING_RATE
                        KERNEL_SIZE = 41
                        BOTTLENECK_SIZE = 32
                        NB_FILTERS = 32
                        PARALLEL_BLOCKS = 3
                        BS = BATCH_SIZE
                        model_str = f"inception_task_{TASK}_lr{LR_INIT}_bs{BS}"
                        
                        
                        model = build_inception_model(
                            input_shape=(ecg_len, 12),
                            num_classes=num_classes,
                            clf=TASK,
                            use_residual=USE_RESIDUAL,
                            depth=DEPTH,
                            lr_init=LR_INIT,
                            kernel_size=KERNEL_SIZE,
                            bottleneck_size=BOTTLENECK_SIZE,
                            nb_filters=NB_FILTERS,
                            parallel_b=PARALLEL_BLOCKS,
                        )
                        

                        
                        #model = build_convNeXt_model(input_shape=(ecg_len, 12),num_classes=num_classes)
                        # Compile model
                        
                        #loss_fn = tf.keras.losses.BinaryFocalCrossentropy()    
                        loss_fn = AsymmetricFocalLoss_tensorflow(gamma_pos=GAMMA_POSITIVE, gamma_neg=GAMMA_NEGATIVE)
                        optimizer = MuonKeras(learning_rate=LR_INIT)
                        metrics = [
                            tf.keras.metrics.AUC(
                                num_thresholds=200,
                                curve="ROC",
                                summation_method="interpolation",
                                name="AUROC",
                                multi_label=False,
                            ),
                            tf.keras.metrics.AUC(
                                num_thresholds=200,
                                curve="PR",
                                summation_method="interpolation",
                                name="AUPRC",
                                multi_label=False,
                            ),
                        ]
                        model.compile(loss=loss_fn, optimizer=optimizer, metrics=metrics)
                        print("Model successfully compiled..")
                        print("Free mem: ", psutil.virtual_memory())

                        # ---------- TF datasets ----------
                        # wrap numpy arrays into tf.data.Datasets
                        train_ds = tf.data.Dataset.from_tensor_slices((X_train, y_train))
                        train_ds = train_ds.shuffle(buffer_size=min(10000, X_train.shape[0])).batch(BS).prefetch(tf.data.AUTOTUNE)
                        val_ds = tf.data.Dataset.from_tensor_slices((X_val, y_val))
                        val_ds = val_ds.batch(BS).prefetch(tf.data.AUTOTUNE)

                        # ---------- Callbacks ----------
                        checkpoint_filepath = os.path.join("./eval", model_str + "_best.weights.h5")
                        os.makedirs("./eval", exist_ok=True)

                        mc = tf.keras.callbacks.ModelCheckpoint(
                            checkpoint_filepath,
                            monitor="val_AUROC",
                            mode="max",
                            save_best_only=True,
                            save_weights_only=True,
                            verbose=1,
                        )
                        rlrop = tf.keras.callbacks.ReduceLROnPlateau(monitor="val_AUROC", patience=3, factor=0.1, mode="max", verbose=1)
                        earlystop = tf.keras.callbacks.EarlyStopping(monitor="val_AUROC", patience=7, mode="max", restore_best_weights=False, verbose=1)

                        class WandbLogger(tf.keras.callbacks.Callback):
                            def on_epoch_end(self, epoch, logs=None):
                                logs = logs or {}
                                wandb.log({
                                    "val_AUROC": logs.get("val_AUROC"),
                                    "val_AUPRC": logs.get("val_AUPRC"),
                                    "train_loss": logs.get("loss"),
                                    "val_loss": logs.get("val_loss"),
                                    "epoch": epoch,
                                })

                        wandb_cb = WandbLogger()

                        callbacks = [mc, rlrop, earlystop, wandb_cb]

                        # ---------- Train ----------
                        steps_per_epoch = max(1, int(np.ceil(X_train.shape[0] / BS)))
                        validation_steps = max(1, int(np.ceil(X_val.shape[0] / BS)))
                        print("globals().items():", globals().items())

                        history = model.fit(
                            train_ds,
                            epochs=EPOCHS,
                            steps_per_epoch=steps_per_epoch,
                            validation_data=val_ds,
                            validation_steps=validation_steps,
                            callbacks=callbacks,
                            verbose=1,
                        )

                        # ---------- Load best weights & final evaluation ----------
                        if os.path.exists(checkpoint_filepath):
                            print("Loading best weights from:", checkpoint_filepath)
                            model.load_weights(checkpoint_filepath)
                        else:
                            print("No checkpoint found at", checkpoint_filepath, "- using final model weights")

                        # Predict on validation set (numpy)
                        all_pred_prob = model.predict(X_val, batch_size=BS).squeeze()
                        # ensure shape (N,) or (N,1) handled by your binary evaluation
                        all_gt = y_val.squeeze()
                        # Convert to numpy arrays if tf tensors
                        if isinstance(all_pred_prob, tf.Tensor):
                            all_pred_prob = all_pred_prob.numpy()
                        if isinstance(all_gt, tf.Tensor):
                            all_gt = all_gt.numpy()

                        # Evaluate using your existing helper
                        res, val_auroc, res_sens, res_spec, res_f1, val_auprc, val_ppv, thre = binary_eval_with_dynamic_thresh(
                            all_gt, all_pred_prob
                        )

                        wandb.log({
                            "final_val/AUROC_class3": val_auroc,
                            "final_val/AUPRC_class3": val_auprc,
                            "final_val/Sensitivity_class3": res_sens,
                            "final_val/Specificity_class3": res_spec,
                            "final_val/Precision_class3": val_ppv,
                            "final_val/F1_class3": res_f1,
                            "final_val/threshold_class3": thre,
                        })

                        log_confusion_matrix(all_gt, (all_pred_prob > thre) * 1, fold, epoch=EPOCHS)

                        # Specialty subgroup ROC/PRC (keep your code)
                        indices_nstemi = y_val_info.index[
                            (y_val_info["Indikasjon"] == "NSTEMI")
                            | (y_val_info["Indikasjon"] == "UAP")
                            | (y_val_info["Indikasjon"] == "ingen")
                        ].tolist()
                        indices_stemi = y_val_info.index[
                            (y_val_info["Indikasjon"] == "STEMI") | (y_val_info["Indikasjon"] == "ingen")
                        ].tolist()

                        if len(indices_stemi) > 0:
                            fpr_stemi, tpr_stemi, _ = roc_curve(all_gt[indices_stemi], all_pred_prob[indices_stemi])
                            roc_auc_stemi = auc(fpr_stemi, tpr_stemi)
                            prc_stemi = average_precision_score(all_gt[indices_stemi], all_pred_prob[indices_stemi])
                        else:
                            roc_auc_stemi = None
                            prc_stemi = None

                        if len(indices_nstemi) > 0:
                            fpr_nstemi, tpr_nstemi, _ = roc_curve(all_gt[indices_nstemi], all_pred_prob[indices_nstemi])
                            roc_auc_nstemi = auc(fpr_nstemi, tpr_nstemi)
                            prc_nstemi = average_precision_score(all_gt[indices_nstemi], all_pred_prob[indices_nstemi])
                        else:
                            roc_auc_nstemi = None
                            prc_nstemi = None

                        wandb.log({
                            "final_val/ROC_stemi": roc_auc_stemi,
                            "final_val/PRC_stemi": prc_stemi,
                            "final_val/ROC_nstemi": roc_auc_nstemi,
                            "final_val/PRC_nstemi": prc_nstemi,
                        })

                        # Save final weights (human-readable)
                        os.makedirs("./models", exist_ok=True)
                        final_weights_path = os.path.join("./models", model_str + ".weights.h5")
                        model.save_weights(final_weights_path)
                        print("Saved final weights to:", final_weights_path)


                        print(f"Cleaning up memory after {fold}...")
                        del X_train, X_val, y_train, y_val
                        del y_val_unprocessed_labels, y_val_info
                        del train_ds, val_ds
                        del model, optimizer, loss_fn, metrics
                        del all_gt, all_pred_prob
                        del history, mc, rlrop, earlystop, wandb_cb, callbacks
                        tf.keras.backend.clear_session()
                        gc.collect()
                        shutil.rmtree("./eval", ignore_errors=True)
                        print(f"Finished cleaning up after {fold}")


    

                    wandb.finish()

                    

if __name__ == '__main__':
    run(get_parser().parse_args(sys.argv[1:]))
