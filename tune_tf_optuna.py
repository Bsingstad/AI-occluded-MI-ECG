import gc
import os
import sys
import argparse
import random

import numpy as np
import optuna
import wandb

import tensorflow as tf

from sklearn.metrics import roc_auc_score

from src.models.model import build_inception_model
from src.models.losses import AsymmetricFocalLoss_tensorflow
from src.models.foundation_model import binary_eval_with_dynamic_thresh
from src.data.ecg.load_data import read_cv_file
from src.data.ecg.preprocess import (
    read_label_file,
    preprocess_labels,
    inclusion_exclusion_new,
)
from src.data.ecg.augmentation import (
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
WANDB_PROJECT = "AIECG-MI"

# TASK / N_CLASSES depend on --loss_type and are set in __main__ before
# study.optimize() runs (task6 binary for "focal", task4 ordinal for "coral").
TASK = None
N_CLASSES = None


# -----------------------------
# MUON OPTIMIZER (TF/Keras)
# -----------------------------
class MuonKeras(tf.keras.optimizers.legacy.Optimizer):
    def __init__(
        self,
        learning_rate=0.02,
        momentum=0.95,
        ns_steps=5,
        adam_lr=3e-4,
        adam_beta1=0.95,
        adam_beta2=0.95,
        adam_eps=1e-8,
        name="Muon",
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
    def _zeropower_newtonschulz(G, steps):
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
# CORAL ORDINAL LOSS (TF port of coral_pytorch.losses.coral_loss)
# -----------------------------
def levels_from_labels(y, num_classes):
    """Convert ordinal integer labels [0, num_classes) into CORAL extended-binary levels."""
    y = np.asarray(y).astype(int).reshape(-1)
    levels = np.zeros((len(y), num_classes - 1), dtype="float32")
    for k in range(num_classes - 1):
        levels[:, k] = (y > k).astype("float32")
    return levels


def coral_probs_np(logits):
    """Convert CORAL logits [N, K-1] into per-class probabilities [N, K]."""
    sig = 1.0 / (1.0 + np.exp(-logits))
    return (
        np.concatenate([np.ones_like(sig[:, :1]), sig], axis=1)
        - np.concatenate([sig, np.zeros_like(sig[:, :1])], axis=1)
    )


def coral_loss_tensorflow(importance_weights=None):
    """Rank-consistent ordinal loss (Cao et al., 2020). Equivalent to
    coral_pytorch.losses.coral_loss, reimplemented in TF since coral_pytorch
    is a torch-only package and this script trains with Keras.
    """
    weights = (
        tf.constant(importance_weights, dtype=tf.float32)
        if importance_weights is not None else None
    )

    def loss_fn(levels, logits):
        levels = tf.cast(levels, logits.dtype)
        per_task_bce = tf.nn.sigmoid_cross_entropy_with_logits(labels=levels, logits=logits)
        if weights is not None:
            per_task_bce = per_task_bce * tf.cast(weights, logits.dtype)
        return tf.reduce_mean(tf.reduce_sum(per_task_bce, axis=1))

    return loss_fn


# -----------------------------
# DATA
# -----------------------------
def load_single_fold(args, rmv_blw, notch, low_pass, minmax_scale):
    df_dev   = read_label_file(args.train_labels)
    cv_split = read_cv_file(args.cv_files)

    fold = sorted(f for f in cv_split.keys() if f.startswith("Fold_"))[-1]

    ecg_path = f"./data/processed/train_ecgs_{fold}_{FS}hz.npy"
    X_dev = np.load(ecg_path)

    if rmv_blw:
        X_dev = remove_baseline_wander(X_dev, fs=FS)
    if notch:
        X_dev = notch_filter(X_dev)
    if low_pass:
        X_dev = lowpass_filter(X_dev)
    if minmax_scale:
        X_dev = minmax_scale_pr_patient_pr_lead(X_dev)

    train_idx = cv_split[fold]["Train"]
    val_idx   = cv_split[fold]["Val"]

    df_train = df_dev.iloc[train_idx]
    df_val   = df_dev.iloc[val_idx]
    X_train  = X_dev[train_idx].copy()
    X_val    = X_dev[val_idx].copy()

    jobid_train = df_dev["jobID"].iloc[train_idx].values
    jobid_val   = df_dev["jobID"].iloc[val_idx].values

    X_train, jobid_train, df_train = inclusion_exclusion_new(X_train, jobid_train, df_train, TASK)
    X_val,   jobid_val,   df_val   = inclusion_exclusion_new(X_val,   jobid_val,   df_val,   TASK)

    ECG_LEN = int(FS * 10)
    if X_train.ndim == 3 and X_train.shape[1] == 12 and X_train.shape[2] == ECG_LEN:
        X_train = np.transpose(X_train, (0, 2, 1))
        X_val   = np.transpose(X_val,   (0, 2, 1))

    y_train = np.asarray(preprocess_labels(df_train["label"].to_numpy(), TASK)).reshape(-1, 1).astype("float32")
    y_val   = np.asarray(preprocess_labels(df_val["label"].to_numpy(),   TASK)).reshape(-1, 1).astype("float32")

    print(f"  Train: {X_train.shape}, classes={np.unique(y_train.flatten(), return_counts=True)}")
    print(f"  Val:   {X_val.shape},   classes={np.unique(y_val.flatten(),   return_counts=True)}")

    return X_train, y_train, X_val, y_val


# -----------------------------
# OBJECTIVE
# -----------------------------
def objective(trial):
    loss_type      = args.loss_type
    initial_lr     = trial.suggest_float("initial_lr",     1e-4, 1e-1, log=True)
    epochs         = trial.suggest_int("epochs",           5,    20)
    rmv_blw        = trial.suggest_categorical("rmv_blw",       [True, False])
    notch          = trial.suggest_categorical("notch_filter",  [True, False])
    low_pass       = trial.suggest_categorical("low_pass",      [True, False])
    minmax_scale   = trial.suggest_categorical("minmax_scale",  [True, False])
    depth          = trial.suggest_int("depth",            3,    8)
    kernel_size    = trial.suggest_categorical("kernel_size",   [21, 41, 61])
    bottleneck_size = trial.suggest_categorical("bottleneck_size", [16, 32, 64])
    nb_filters     = trial.suggest_categorical("nb_filters",    [16, 32, 64])

    wandb_config = {
        "task":            TASK,
        "trial_number":    trial.number,
        "loss_type":       loss_type,
        "initial_lr":      initial_lr,
        "epochs":          epochs,
        "rmv_blw":         rmv_blw,
        "notch_filter":    notch,
        "low_pass":        low_pass,
        "minmax_scale":    minmax_scale,
        "depth":           depth,
        "kernel_size":     kernel_size,
        "bottleneck_size": bottleneck_size,
        "nb_filters":      nb_filters,
    }

    if loss_type == "coral":
        class_weights = [
            trial.suggest_float(f"class_weight_{i}", 0.0, 1.0)
            for i in range(N_CLASSES - 1)
        ]
        wandb_config["class_weights"] = class_weights
    else:
        gamma_positive = trial.suggest_float("gamma_positive", 0.0, 4.0)
        gamma_negative = trial.suggest_float("gamma_negative", 0.0, 4.0)
        wandb_config["gamma_positive"] = gamma_positive
        wandb_config["gamma_negative"] = gamma_negative

    wandb.init(
        project=WANDB_PROJECT,
        name=f"inception_trial_{trial.number}",
        group="optuna_inception",
        tags=["optuna", "inception", "cosine_decay", loss_type],
        config=wandb_config,
        reinit=True,
    )

    try:
        X_train, y_train, X_val, y_val = load_single_fold(
            args, rmv_blw, notch, low_pass, minmax_scale
        )

        ecg_len     = X_train.shape[1]
        num_classes = (N_CLASSES - 1) if loss_type == "coral" else 1
        model = build_inception_model(
            input_shape=(ecg_len, 12),
            num_classes=num_classes,
            clf=TASK,
            use_residual=True,
            depth=depth,
            lr_init=initial_lr,
            kernel_size=kernel_size,
            bottleneck_size=bottleneck_size,
            nb_filters=nb_filters,
        )

        steps_per_epoch = max(1, len(X_train) // BATCH_SIZE)
        total_steps     = epochs * steps_per_epoch
        lr_schedule     = tf.keras.optimizers.schedules.CosineDecay(
            initial_learning_rate=initial_lr,
            decay_steps=total_steps,
        )
        optimizer = MuonKeras(learning_rate=lr_schedule)

        if loss_type == "coral":
            y_val_int    = y_val.astype(int).reshape(-1)
            levels_train = levels_from_labels(y_train, N_CLASSES)

            loss_fn = coral_loss_tensorflow(importance_weights=class_weights)
            model.compile(loss=loss_fn, optimizer=optimizer)

            train_ds = (
                tf.data.Dataset.from_tensor_slices((X_train, levels_train))
                .shuffle(buffer_size=min(10_000, len(X_train)))
                .batch(BATCH_SIZE)
                .prefetch(tf.data.AUTOTUNE)
            )
            val_ds = (
                tf.data.Dataset.from_tensor_slices(X_val)
                .batch(BATCH_SIZE)
                .prefetch(tf.data.AUTOTUNE)
            )
        else:
            loss_fn = AsymmetricFocalLoss_tensorflow(
                gamma_pos=gamma_positive, gamma_neg=gamma_negative
            )
            keras_metrics = [
                tf.keras.metrics.AUC(num_thresholds=200, curve="ROC",
                                     summation_method="interpolation", name="AUROC"),
            ]
            model.compile(loss=loss_fn, optimizer=optimizer, metrics=keras_metrics)

            train_ds = (
                tf.data.Dataset.from_tensor_slices((X_train, y_train))
                .shuffle(buffer_size=min(10_000, len(X_train)))
                .batch(BATCH_SIZE)
                .prefetch(tf.data.AUTOTUNE)
            )
            val_ds = (
                tf.data.Dataset.from_tensor_slices((X_val, y_val))
                .batch(BATCH_SIZE)
                .prefetch(tf.data.AUTOTUNE)
            )

        best_auroc = 0.0
        cnt        = 0

        for epoch in range(epochs):
            model.fit(train_ds, epochs=1, verbose=0)

            if loss_type == "coral":
                logits    = model.predict(val_ds, verbose=0)
                pred_prob = coral_probs_np(logits)

                if np.any(np.isnan(pred_prob)):
                    wandb.run.summary["status"] = "pruned"
                    raise optuna.exceptions.TrialPruned()

                class_scores = [
                    roc_auc_score((y_val_int == c).astype(int), pred_prob[:, c])
                    for c in range(N_CLASSES)
                ]
                val_auroc = class_scores[-1]

                print(f"  Trial {trial.number} epoch {epoch+1}/{epochs}: "
                      f"class_AUROC={[round(s, 4) for s in class_scores]}")
                log_dict = {f"val/class_{c}/AUROC": s for c, s in enumerate(class_scores)}
                log_dict["val/AUROC"] = val_auroc
                log_dict["epoch"]     = epoch
                wandb.log(log_dict, step=cnt)
            else:
                pred_prob = model.predict(val_ds, verbose=0).squeeze()
                gt        = y_val.squeeze()

                _, val_auroc, _, _, _, _, _, _ = binary_eval_with_dynamic_thresh(gt, pred_prob)
                val_auroc = float(val_auroc)

                print(f"  Trial {trial.number} epoch {epoch+1}/{epochs}: AUROC={val_auroc:.4f}")
                wandb.log({"val/AUROC": val_auroc, "epoch": epoch}, step=cnt)

            cnt += 1

            trial.report(val_auroc, cnt)
            if trial.should_prune():
                wandb.run.summary["status"] = "pruned"
                raise optuna.exceptions.TrialPruned()

            if val_auroc > best_auroc:
                best_auroc = val_auroc

        wandb.run.summary["best_auroc"] = best_auroc
        wandb.run.summary["status"]     = "completed"
        return best_auroc

    finally:
        wandb.finish()
        tf.keras.backend.clear_session()
        gc.collect()


# -----------------------------
# ENTRY POINT
# -----------------------------
def get_parser():
    parser = argparse.ArgumentParser()
    parser.add_argument("-l", "--train_labels", type=str, required=True)
    parser.add_argument("-c", "--cv_files",     type=str, required=True)
    parser.add_argument(
        "--loss_type", type=str, default="focal", choices=["focal", "coral"],
        help="'focal': binary AsymmetricFocalLoss on task6. "
             "'coral': ordinal CORAL loss on task4 (N_CLASSES=4).",
    )
    return parser


if __name__ == "__main__":
    args = get_parser().parse_args(sys.argv[1:])

    if args.loss_type == "coral":
        TASK = "task4"
        N_CLASSES = 4
    else:
        TASK = "task6"
        N_CLASSES = 2

    study = optuna.create_study(
        study_name=f"ecg_inception_optuna_{args.loss_type}_no_pruning",
        direction="maximize",
        storage=f"sqlite:///ecg_inception_optuna_{args.loss_type}_no_pruning.db",
        load_if_exists=True,
        pruner=optuna.pruners.NopPruner(),
    )

    study.optimize(objective, n_trials=50)

    with wandb.init(
        project=WANDB_PROJECT,
        name="optuna_inception_summary",
        group="optuna_inception",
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
