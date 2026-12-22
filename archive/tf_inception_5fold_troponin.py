import gc
import os
import sys
import argparse
import random

import numpy as np
import pandas as pd
import wandb
import psutil
import optuna

import tensorflow as tf

from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from scipy.stats import pearsonr

from src.models.model_priv import build_inception_feature_extractor

from src.data.ecg.preprocess import (
    read_label_file,
    inclusion_exclusion_new,
)
from src.data.ecg.load_data import read_cv_file
from src.data.ecg.augmentation import (
    scale_pr_patient_pr_lead,
    minmax_scale_pr_patient_pr_lead,
    lowpass_filter,
    remove_baseline_wander,
    notch_filter,
)

os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'

# -----------------------------
# GLOBAL CONFIG
# -----------------------------
SEED = 1
np.random.seed(SEED)
random.seed(SEED)
tf.random.set_seed(SEED)

BATCH_SIZE = 32
FS = 500
TASK = "task6"
DATASET_DATE = "2026-04-17"
WANDB_PROJECT = "AIECG-MI"

OPTUNA_STUDY_NAME = "ecg_inception_optuna_no_pruning"
OPTUNA_STORAGE    = "sqlite:///ecg_inception_optuna_no_pruning.db"

# -----------------------------
# TROPONIN REGRESSION CONFIG
# -----------------------------
# This script trains a plain InceptionTime regressor to estimate hs-troponin
# from the 12-lead ECG. The target is read straight from the label CSV.
TARGET_COL = "troponin_max"


# -----------------------------
# HYPERPARAMETERS (best trial from Optuna)
# -----------------------------
def load_best_hp():
    study = optuna.load_study(study_name=OPTUNA_STUDY_NAME, storage=OPTUNA_STORAGE)
    best  = study.best_params
    print(f"Loaded Optuna best params (AUROC={study.best_value:.4f}):")
    for k, v in best.items():
        print(f"  {k}: {v}")

    return {
        "epochs":          best["epochs"],
        "learning_rate":   best["initial_lr"],
        "rmv_blw":         best["rmv_blw"],
        "low_pass":        best["low_pass"],
        "notch_filter":    best["notch_filter"],
        "std_scale":       False,
        "minmax_scale":    best["minmax_scale"],
        "gamma_positive":  best["gamma_positive"],
        "gamma_negative":  best["gamma_negative"],
        "use_residual":    True,
        "depth":           best["depth"],
        "kernel_size":     best["kernel_size"],
        "bottleneck_size": best["bottleneck_size"],
        "nb_filters":      best["nb_filters"],
    }


HP = load_best_hp()


# -----------------------------
# MUON OPTIMIZER (TF/Keras)
# -----------------------------
class MuonKeras(tf.keras.optimizers.legacy.Optimizer):
    """
    Muon optimizer for Keras/TensorFlow.

    Matrix parameters (ndim >= 2): SGD with Nesterov momentum followed by
    Newton-Schulz orthogonalisation of the update direction.
    Vector / scalar parameters (ndim < 2): plain Adam (biases, BN scales, etc.)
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
        lr   = self._decayed_lr(var.dtype)
        step = tf.cast(self.iterations + 1, var.dtype)

        if len(var.shape) >= 2:
            mu  = tf.cast(self.momentum, var.dtype)
            buf = self.get_slot(var, "momentum")
            buf_update = buf.assign(mu * buf + grad)
            g = grad + mu * buf_update

            orig_shape = tf.shape(grad)
            g2 = tf.reshape(g, [orig_shape[0], -1])

            # Newton-Schulz builds an [n,n] matrix — skip it for large weights to avoid OOM.
            # After potential transpose, n = max(rows, cols) of the 2D-reshaped weight.
            s   = var.shape.as_list()
            n0  = s[0]
            nel = var.shape.num_elements()
            n1  = (nel // n0) if (n0 and nel) else None
            if n0 and n1 and max(n0, n1) <= 4096:
                g2 = self._zeropower_newtonschulz(g2, self.ns_steps)
            else:
                g2 = g2 / (tf.norm(g2) + 1e-7)

            n, m = tf.shape(g2)[0], tf.shape(g2)[1]
            g2 = g2 * tf.math.sqrt(tf.cast(tf.maximum(n, m), g2.dtype))
            g  = tf.reshape(g2, orig_shape)
            return var.assign_sub(lr * g)
        else:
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


# -----------------------------
# DATA
# -----------------------------
def load_fold(args, fold_name):
    df_dev   = read_label_file(args.train_labels)
    cv_split = read_cv_file(args.cv_files)

    ecg_path = f"./data/processed/train_ecgs_{fold_name}_{FS}hz.npy"
    X_dev = np.load(ecg_path)

    train_idx = cv_split[fold_name]["Train"]
    val_idx   = cv_split[fold_name]["Val"]

    df_train    = df_dev.iloc[train_idx]
    df_val      = df_dev.iloc[val_idx]
    X_train     = X_dev[train_idx].copy()
    X_val       = X_dev[val_idx].copy()
    jobid_train = np.asarray(df_dev["jobID"].iloc[train_idx])
    jobid_val   = np.asarray(df_dev["jobID"].iloc[val_idx])
    del X_dev
    gc.collect()

    X_train, jobid_train, df_train = inclusion_exclusion_new(X_train, jobid_train, df_train, TASK)
    X_val,   jobid_val,   df_val   = inclusion_exclusion_new(X_val,   jobid_val,   df_val,   TASK)

    # Drop rows without a troponin_max value -- can't train/evaluate without it.
    train_mask = pd.to_numeric(df_train[TARGET_COL], errors="coerce").notna().to_numpy()
    val_mask   = pd.to_numeric(df_val[TARGET_COL],   errors="coerce").notna().to_numpy()
    X_train, df_train = X_train[train_mask], df_train[train_mask]
    X_val,   df_val   = X_val[val_mask],     df_val[val_mask]

    if HP["rmv_blw"]:
        print("Removing baseline wander...")
        X_train = remove_baseline_wander(X_train, fs=FS)
        X_val   = remove_baseline_wander(X_val,   fs=FS)
    if HP["low_pass"]:
        print("Applying low-pass filter...")
        X_train = lowpass_filter(X_train)
        X_val   = lowpass_filter(X_val)
    if HP["notch_filter"]:
        print("Applying notch filter...")
        X_train = notch_filter(X_train)
        X_val   = notch_filter(X_val)
    if HP["std_scale"]:
        print("Applying standard scaler...")
        X_train = scale_pr_patient_pr_lead(X_train)
        X_val   = scale_pr_patient_pr_lead(X_val)
    if HP["minmax_scale"]:
        print("Applying MinMax scaler...")
        X_train = minmax_scale_pr_patient_pr_lead(X_train)
        X_val   = minmax_scale_pr_patient_pr_lead(X_val)

    ECG_LEN = int(FS * 10)
    if X_train.ndim == 3 and X_train.shape[1] == 12 and X_train.shape[2] == ECG_LEN:
        X_train = np.transpose(X_train, (0, 2, 1))
        X_val   = np.transpose(X_val,   (0, 2, 1))
        print("Transposed (N,12,L) -> (N,L,12)")

    y_train = df_train[TARGET_COL].to_numpy(dtype="float32").reshape(-1, 1)
    y_val   = df_val[TARGET_COL].to_numpy(dtype="float32").reshape(-1, 1)

    print(f"  Train: {X_train.shape}, troponin_max mean={y_train.mean():.3f} std={y_train.std():.3f}")
    print(f"  Val:   {X_val.shape},   troponin_max mean={y_val.mean():.3f} std={y_val.std():.3f}")

    return X_train, y_train, X_val, y_val


# -----------------------------
# EVALUATION
# -----------------------------
def evaluate(model, X_val, y_val):
    """Returns metrics with val/ prefix keys. Logging is handled by the caller."""
    all_pred = model.predict(X_val, batch_size=BATCH_SIZE).squeeze()
    all_gt   = y_val.squeeze()

    if isinstance(all_pred, tf.Tensor):
        all_pred = all_pred.numpy()
    if isinstance(all_gt, tf.Tensor):
        all_gt = all_gt.numpy()

    corr, _ = pearsonr(all_gt, all_pred)
    metrics = {
        "val/MAE":  mean_absolute_error(all_gt, all_pred),
        "val/RMSE": np.sqrt(mean_squared_error(all_gt, all_pred)),
        "val/R2":   r2_score(all_gt, all_pred),
        "val/PearsonR": corr,
    }

    return metrics, all_pred


# -----------------------------
# FOLD TRAINING
# -----------------------------
def train_fold(args, fold_name, fold_idx, global_step):
    """Train one fold. Expects wandb to already be initialised by the caller."""
    prefix = f"fold_{fold_idx + 1}"
    try:
        print(f"Free mem: {psutil.virtual_memory()}")

        X_train, y_train, X_val, y_val = load_fold(args, fold_name)

        ecg_len   = X_train.shape[1]
        model_str = f"inception_{TASK}_lr{HP['learning_rate']:.5f}_bs{BATCH_SIZE}_{fold_name}"

        steps_per_epoch = max(1, X_train.shape[0] // BATCH_SIZE)
        total_steps     = HP["epochs"] * steps_per_epoch
        lr_schedule     = tf.keras.optimizers.schedules.CosineDecay(
            initial_learning_rate=HP["learning_rate"],
            decay_steps=total_steps,
        )

        optimizer = MuonKeras(learning_rate=lr_schedule)

        backbone = build_inception_feature_extractor(
            input_shape=(ecg_len, 12),
            depth=HP["depth"],
            use_residual=HP["use_residual"],
            kernel_size=HP["kernel_size"],
            bottleneck_size=HP["bottleneck_size"],
            nb_filters=HP["nb_filters"],
        )
        gap_layer    = tf.keras.layers.GlobalAveragePooling1D(name="feature_vector")(backbone.output)
        output_layer = tf.keras.layers.Dense(1, activation="linear", name="troponin_max")(gap_layer)
        model = tf.keras.models.Model(inputs=backbone.input, outputs=output_layer)
        model.compile(optimizer=optimizer, loss="mse", metrics=["mae"])
        print(f"  Model compiled. Free mem: {psutil.virtual_memory()}")

        train_ds = (
            tf.data.Dataset.from_tensor_slices((X_train, y_train))
            .shuffle(buffer_size=min(10_000, X_train.shape[0]))
            .batch(BATCH_SIZE)
            .prefetch(tf.data.AUTOTUNE)
        )
        val_ds = (
            tf.data.Dataset.from_tensor_slices((X_val, y_val))
            .batch(BATCH_SIZE)
            .prefetch(tf.data.AUTOTUNE)
        )

        os.makedirs("./eval", exist_ok=True)
        checkpoint_filepath = os.path.join("./eval", model_str + "_best.weights.h5")

        best_mae = np.inf
        step     = global_step

        for epoch in range(HP["epochs"]):
            history = model.fit(train_ds, epochs=1, verbose=1)

            pred      = model.predict(val_ds, verbose=0).squeeze()
            gt        = y_val.squeeze()
            val_mae   = float(mean_absolute_error(gt, pred))

            print(f"  {prefix} epoch {epoch+1}/{HP['epochs']}: MAE={val_mae:.4f}")
            wandb.log({
                "epoch":               epoch,
                f"{prefix}/train/loss": history.history.get("loss", [None])[0],
                f"{prefix}/train/mae":  history.history.get("mae", [None])[0],
                f"{prefix}/val/MAE":    val_mae,
            }, step=step)
            step += 1

            if val_mae < best_mae:
                best_mae = val_mae
                model.save_weights(checkpoint_filepath)

        global_step = step

        if os.path.exists(checkpoint_filepath):
            model.load_weights(checkpoint_filepath)
            print(f"  Loaded best weights from: {checkpoint_filepath}")

        metrics, all_pred = evaluate(model, X_val, y_val)

        wandb.log({f"{prefix}/{k}": v for k, v in metrics.items()}, step=global_step)

        best_mae = metrics.get("val/MAE", best_mae)
        wandb.run.summary[f"{prefix}/best_mae"] = best_mae

        os.makedirs("./models", exist_ok=True)
        weights_path = os.path.join("./models", model_str + ".weights.h5")
        model.save_weights(weights_path)
        print(f"  Saved weights to: {weights_path}")

        global_step += 1
        return {"best_mae": best_mae, "final_metrics": metrics}, global_step

    finally:
        print(f"  Cleaning up after {fold_name}...")
        tf.keras.backend.clear_session()
        gc.collect()


# -----------------------------
# ENTRY POINT
# -----------------------------
def get_parser():
    parser = argparse.ArgumentParser(
        description="5-fold CV training of an InceptionTime regressor that "
                    "estimates hs-troponin (troponin_max) from the 12-lead ECG."
    )
    parser.add_argument("-l", "--train_labels", type=str, required=True)
    parser.add_argument("-c", "--cv_files",     type=str, required=True)
    return parser


if __name__ == "__main__":
    args = get_parser().parse_args(sys.argv[1:])

    cv_split   = read_cv_file(args.cv_files)
    fold_names = sorted(f for f in cv_split.keys() if f.startswith("Fold_"))

    wandb.init(
        project=WANDB_PROJECT,
        name="5fold_inception_troponin_regression",
        tags=["5fold", "inception", "troponin_regression"],
        config={"task": TASK, "dataset_date": DATASET_DATE, "target_col": TARGET_COL, **HP},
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
    metric_keys  = fold_results[0]["final_metrics"].keys()
    avg_metrics  = {k: float(np.mean([r["final_metrics"][k] for r in fold_results])) for k in metric_keys}
    avg_best_mae = float(np.mean([r["best_mae"] for r in fold_results]))

    wandb.log({f"avg/{k}": v for k, v in avg_metrics.items()}, step=global_step)
    wandb.run.summary["avg_best_mae"] = avg_best_mae
    wandb.finish()

    print("\n" + "="*60)
    print("5-FOLD CV SUMMARY")
    print("="*60)
    for fold_idx, result in enumerate(fold_results):
        print(f"  Fold {fold_idx+1}: best MAE = {result['best_mae']:.4f}")
    print(f"  Average:  best MAE = {avg_best_mae:.4f}")
