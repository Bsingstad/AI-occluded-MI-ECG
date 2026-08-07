import gc
import os
import sys
import argparse
import random

import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
import wandb
import psutil
import optuna

import tensorflow as tf

from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    roc_curve,
    auc,
)

from src.models.model import build_inception_model
from src.models.losses import AsymmetricFocalLoss_tensorflow
from src.models.foundation_model import binary_eval_with_dynamic_thresh

from src.data.ecg.preprocess import (
    read_label_file,
    inclusion_exclusion_new,
    preprocess_labels,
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
# HELPERS
# -----------------------------
def log_confusion_matrix(all_labels, all_preds, tag, step):
    cm = confusion_matrix(all_labels, all_preds)
    fig, ax = plt.subplots(figsize=(5, 5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=[f"Class {i}" for i in range(cm.shape[0])],
                yticklabels=[f"Class {i}" for i in range(cm.shape[0])],
                ax=ax)
    ax.set_xlabel("Predicted label")
    ax.set_ylabel("True label")
    ax.set_title(f"Confusion Matrix — {tag}")
    plt.tight_layout()
    wandb.log({f"confusion_matrix/{tag}": wandb.Image(fig)}, step=step)
    plt.close(fig)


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

    y_train = np.asarray(preprocess_labels(df_train["label"].to_numpy(), TASK)).reshape(-1, 1).astype("float32")
    y_val   = np.asarray(preprocess_labels(df_val["label"].to_numpy(),   TASK)).reshape(-1, 1).astype("float32")

    print(f"  Train: {X_train.shape}, classes={np.unique(y_train.flatten(), return_counts=True)}")
    print(f"  Val:   {X_val.shape},   classes={np.unique(y_val.flatten(),   return_counts=True)}")

    return X_train, y_train, X_val, y_val, df_val


# -----------------------------
# EVALUATION
# -----------------------------
def evaluate(model, X_val, y_val, df_val):
    """Returns metrics with val/ prefix keys. Logging is handled by the caller."""
    all_pred_prob = model.predict(X_val, batch_size=BATCH_SIZE).squeeze()
    all_gt        = y_val.squeeze()

    if isinstance(all_pred_prob, tf.Tensor):
        all_pred_prob = all_pred_prob.numpy()
    if isinstance(all_gt, tf.Tensor):
        all_gt = all_gt.numpy()

    _, val_auroc, res_sens, res_spec, res_f1, val_auprc, val_ppv, thre = binary_eval_with_dynamic_thresh(
        all_gt, all_pred_prob
    )

    metrics = {
        "val/AUROC":       val_auroc,
        "val/AUPRC":       val_auprc,
        "val/Sensitivity": res_sens,
        "val/Specificity": res_spec,
        "val/Precision":   val_ppv,
        "val/F1":          res_f1,
        "val/threshold":   thre,
    }

    if df_val is not None and "Indikasjon" in df_val.columns:
        indikasjon = df_val["Indikasjon"].reset_index(drop=True)
        idx_stemi  = indikasjon.index[indikasjon.isin(["STEMI", "ingen"])].tolist()
        idx_nstemi = indikasjon.index[indikasjon.isin(["NSTEMI", "UAP", "ingen"])].tolist()

        for grp, idx in [("STEMI", idx_stemi), ("NSTEMI", idx_nstemi)]:
            if len(idx) > 0:
                try:
                    fpr, tpr, _ = roc_curve(all_gt[idx], all_pred_prob[idx])
                    metrics[f"val/ROC_{grp}"] = auc(fpr, tpr)
                    metrics[f"val/PRC_{grp}"] = average_precision_score(all_gt[idx], all_pred_prob[idx])
                except ValueError:
                    pass

    return metrics, all_pred_prob, thre


# -----------------------------
# FOLD TRAINING
# -----------------------------
def train_fold(args, fold_name, fold_idx, global_step):
    """Train one fold. Expects wandb to already be initialised by the caller."""
    prefix = f"fold_{fold_idx + 1}"
    try:
        print(f"Free mem: {psutil.virtual_memory()}")

        X_train, y_train, X_val, y_val, df_val = load_fold(args, fold_name)

        ecg_len   = X_train.shape[1]
        model_str = f"inception_{TASK}_lr{HP['learning_rate']:.5f}_bs{BATCH_SIZE}_{fold_name}"

        model = build_inception_model(
            input_shape=(ecg_len, 12),
            num_classes=1,
            clf=TASK,
            use_residual=HP["use_residual"],
            depth=HP["depth"],
            lr_init=HP["learning_rate"],
            kernel_size=HP["kernel_size"],
            bottleneck_size=HP["bottleneck_size"],
            nb_filters=HP["nb_filters"],
        )

        steps_per_epoch = max(1, X_train.shape[0] // BATCH_SIZE)
        total_steps     = HP["epochs"] * steps_per_epoch
        lr_schedule     = tf.keras.optimizers.schedules.CosineDecay(
            initial_learning_rate=HP["learning_rate"],
            decay_steps=total_steps,
        )

        loss_fn       = AsymmetricFocalLoss_tensorflow(gamma_pos=HP["gamma_positive"], gamma_neg=HP["gamma_negative"])
        optimizer     = MuonKeras(learning_rate=lr_schedule)
        keras_metrics = [
            tf.keras.metrics.AUC(num_thresholds=200, curve="ROC", summation_method="interpolation", name="AUROC"),
            tf.keras.metrics.AUC(num_thresholds=200, curve="PR",  summation_method="interpolation", name="AUPRC"),
        ]
        model.compile(loss=loss_fn, optimizer=optimizer, metrics=keras_metrics)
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

        best_auroc = 0.0
        step       = global_step

        for epoch in range(HP["epochs"]):
            history = model.fit(train_ds, epochs=1, verbose=1)

            pred_prob = model.predict(val_ds, verbose=0).squeeze()
            gt        = y_val.squeeze()
            _, val_auroc, _, _, _, _, _, _ = binary_eval_with_dynamic_thresh(gt, pred_prob)
            val_auroc = float(val_auroc)

            print(f"  {prefix} epoch {epoch+1}/{HP['epochs']}: AUROC={val_auroc:.4f}")
            wandb.log({
                "epoch":                 epoch,
                f"{prefix}/train/loss":  history.history.get("loss", [None])[0],
                f"{prefix}/train/AUROC": history.history.get("AUROC", [None])[0],
                f"{prefix}/train/AUPRC": history.history.get("AUPRC", [None])[0],
                f"{prefix}/val/AUROC":   val_auroc,
            }, step=step)
            step += 1

            if val_auroc > best_auroc:
                best_auroc = val_auroc
                model.save_weights(checkpoint_filepath)

        global_step = step

        if os.path.exists(checkpoint_filepath):
            model.load_weights(checkpoint_filepath)
            print(f"  Loaded best weights from: {checkpoint_filepath}")

        metrics, all_pred_prob, thre = evaluate(model, X_val, y_val, df_val)

        wandb.log({f"{prefix}/{k}": v for k, v in metrics.items()}, step=global_step)
        log_confusion_matrix(y_val.squeeze(), (all_pred_prob > thre).astype(int), prefix, global_step)

        best_auroc = metrics.get("val/AUROC", best_auroc)
        wandb.run.summary[f"{prefix}/best_auroc"] = best_auroc

        os.makedirs("./models", exist_ok=True)
        weights_path = os.path.join("./models", model_str + ".weights.h5")
        model.save_weights(weights_path)
        print(f"  Saved weights to: {weights_path}")

        global_step += 1
        return {"best_auroc": best_auroc, "final_metrics": metrics}, global_step

    finally:
        print(f"  Cleaning up after {fold_name}...")
        tf.keras.backend.clear_session()
        gc.collect()


# -----------------------------
# ENTRY POINT
# -----------------------------
def get_parser():
    parser = argparse.ArgumentParser()
    parser.add_argument("-l", "--train_labels", type=str, required=True)
    parser.add_argument("-c", "--cv_files",     type=str, required=True)
    return parser


if __name__ == "__main__":
    args = get_parser().parse_args(sys.argv[1:])

    cv_split   = read_cv_file(args.cv_files)
    fold_names = sorted(f for f in cv_split.keys() if f.startswith("Fold_"))

    wandb.init(
        project=WANDB_PROJECT,
        name="5fold_inception",
        tags=["5fold", "inception"],
        config={"task": TASK, "dataset_date": DATASET_DATE, **HP},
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
    metric_keys    = fold_results[0]["final_metrics"].keys()
    avg_metrics    = {k: float(np.mean([r["final_metrics"][k] for r in fold_results])) for k in metric_keys}
    avg_best_auroc = float(np.mean([r["best_auroc"] for r in fold_results]))

    wandb.log({f"avg/{k}": v for k, v in avg_metrics.items()}, step=global_step)
    wandb.run.summary["avg_best_auroc"] = avg_best_auroc
    wandb.finish()

    print("\n" + "="*60)
    print("5-FOLD CV SUMMARY")
    print("="*60)
    for fold_idx, result in enumerate(fold_results):
        print(f"  Fold {fold_idx+1}: best AUROC = {result['best_auroc']:.4f}")
    print(f"  Average:  best AUROC = {avg_best_auroc:.4f}")
