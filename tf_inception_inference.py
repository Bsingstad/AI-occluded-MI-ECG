import gc
import os
import sys
import argparse
import random

import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
import umap
import wandb
import psutil
import time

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
from src.data.ecg.load_data import load_ecg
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

# -----------------------------
# FIXED HYPERPARAMETERS
# -----------------------------
HP = {
    "epochs":          15,
    "learning_rate":   1e-3,
    "rmv_blw":         False,
    "low_pass":        False,
    "notch_filter":    False,
    "std_scale":       False,
    "minmax_scale":    False,
    "gamma_positive":  1.0,
    "gamma_negative":  1.0,
    "alpha":           0.5,
    "use_residual":    True,
    "depth":           6,
    "kernel_size":     41,
    "bottleneck_size": 32,
    "nb_filters":      32,
    "parallel_blocks": 3,
}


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
        lr   = tf.cast(self._get_hyper("learning_rate"), var.dtype)
        step = tf.cast(self.iterations + 1, var.dtype)

        if len(var.shape) >= 2:
            mu  = tf.cast(self.momentum, var.dtype)
            buf = self.get_slot(var, "momentum")
            buf_update = buf.assign(mu * buf + grad)
            g = grad + mu * buf_update

            orig_shape = tf.shape(grad)
            g2 = tf.reshape(g, [orig_shape[0], -1])
            g2 = self._zeropower_newtonschulz(g2, self.ns_steps)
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


def extract_latent_features(model, X):
    """Extract features from the penultimate layer for UMAP visualisation."""
    feature_model = tf.keras.Model(inputs=model.input, outputs=model.layers[-2].output)
    return feature_model.predict(X, batch_size=BATCH_SIZE, verbose=0)


# -----------------------------
# DATA
# -----------------------------
def load_data(args):
    df_train = read_label_file(args.train_labels)
    df_test  = read_label_file(args.test_labels)

    train_name = "train_ecgs_all"
    test_name  = "test_ecgs"
    train_path = f"./data/processed/{train_name}_{FS}hz.npy"
    test_path  = f"./data/processed/{test_name}_{FS}hz.npy"

    _ = load_ecg(args.data_folder, df_train["jobID"], FS, name=train_name)
    _ = load_ecg(args.data_folder, df_test["jobID"],  FS, name=test_name)

    X_train = np.load(train_path)
    X_test  = np.load(test_path)

    jobid_train = np.asarray(df_train["jobID"])
    jobid_test  = np.asarray(df_test["jobID"])

    X_train, jobid_train, df_train = inclusion_exclusion_new(X_train, jobid_train, df_train, TASK)
    X_test,  jobid_test,  df_test  = inclusion_exclusion_new(X_test,  jobid_test,  df_test,  TASK)

    if HP["rmv_blw"]:
        print("Removing baseline wander...")
        X_train = remove_baseline_wander(X_train, fs=FS)
        X_test  = remove_baseline_wander(X_test,  fs=FS)
    if HP["low_pass"]:
        print("Applying low-pass filter...")
        X_train = lowpass_filter(X_train)
        X_test  = lowpass_filter(X_test)
    if HP["notch_filter"]:
        print("Applying notch filter...")
        X_train = notch_filter(X_train)
        X_test  = notch_filter(X_test)
    if HP["std_scale"]:
        print("Applying standard scaler...")
        X_train = scale_pr_patient_pr_lead(X_train)
        X_test  = scale_pr_patient_pr_lead(X_test)
    if HP["minmax_scale"]:
        print("Applying MinMax scaler...")
        X_train = minmax_scale_pr_patient_pr_lead(X_train)
        X_test  = minmax_scale_pr_patient_pr_lead(X_test)

    ECG_LEN = int(FS * 10)
    if X_train.ndim == 3 and X_train.shape[1] == 12 and X_train.shape[2] == ECG_LEN:
        X_train = np.transpose(X_train, (0, 2, 1))
        X_test  = np.transpose(X_test,  (0, 2, 1))
        print("Transposed (N,12,L) -> (N,L,12)")

    y_train = np.asarray(preprocess_labels(df_train["label"].to_numpy(), TASK)).reshape(-1, 1).astype("float32")
    y_test  = np.asarray(preprocess_labels(df_test["label"].to_numpy(),  TASK)).reshape(-1, 1).astype("float32")

    print(f"Train: {X_train.shape}, classes={np.unique(y_train.flatten(), return_counts=True)}")
    print(f"Test:  {X_test.shape},  classes={np.unique(y_test.flatten(),  return_counts=True)}")

    return X_train, y_train, X_test, y_test, df_test


# -----------------------------
# EVALUATION
# -----------------------------
def evaluate(model, X_test, y_test, df_test, global_step):
    all_pred_prob = model.predict(X_test, batch_size=BATCH_SIZE).squeeze()
    all_gt        = y_test.squeeze()

    if isinstance(all_pred_prob, tf.Tensor):
        all_pred_prob = all_pred_prob.numpy()
    if isinstance(all_gt, tf.Tensor):
        all_gt = all_gt.numpy()

    _, val_auroc, res_sens, res_spec, res_f1, val_auprc, val_ppv, thre = binary_eval_with_dynamic_thresh(
        all_gt, all_pred_prob
    )

    metrics = {
        "test/AUROC":       val_auroc,
        "test/AUPRC":       val_auprc,
        "test/Sensitivity": res_sens,
        "test/Specificity": res_spec,
        "test/Precision":   val_ppv,
        "test/F1":          res_f1,
        "test/threshold":   thre,
    }

    if df_test is not None and "Indikasjon" in df_test.columns:
        indikasjon  = df_test["Indikasjon"].reset_index(drop=True)
        idx_stemi   = indikasjon.index[indikasjon.isin(["STEMI", "ingen"])].tolist()
        idx_nstemi  = indikasjon.index[indikasjon.isin(["NSTEMI", "UAP", "ingen"])].tolist()

        for grp, idx in [("STEMI", idx_stemi), ("NSTEMI", idx_nstemi)]:
            if len(idx) > 0:
                try:
                    fpr, tpr, _ = roc_curve(all_gt[idx], all_pred_prob[idx])
                    metrics[f"test/ROC_{grp}"] = auc(fpr, tpr)
                    metrics[f"test/PRC_{grp}"] = average_precision_score(all_gt[idx], all_pred_prob[idx])
                except ValueError:
                    pass

    wandb.log(metrics, step=global_step)
    log_confusion_matrix(all_gt, (all_pred_prob > thre).astype(int), "test", global_step)

    return metrics, all_pred_prob, thre


# -----------------------------
# TRAINING
# -----------------------------
def train(args):
    print("Free mem:", psutil.virtual_memory())
    X_train, y_train, X_test, y_test, df_test = load_data(args)

    ecg_len   = X_train.shape[1]
    model_str = f"inception_{TASK}_lr{HP['learning_rate']}_bs{BATCH_SIZE}"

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
        parallel_b=HP["parallel_blocks"],
    )

    loss_fn      = AsymmetricFocalLoss_tensorflow(gamma_pos=HP["gamma_positive"], gamma_neg=HP["gamma_negative"])
    optimizer    = MuonKeras(learning_rate=HP["learning_rate"])
    keras_metrics = [
        tf.keras.metrics.AUC(num_thresholds=200, curve="ROC", summation_method="interpolation", name="AUROC"),
        tf.keras.metrics.AUC(num_thresholds=200, curve="PR",  summation_method="interpolation", name="AUPRC"),
    ]
    model.compile(loss=loss_fn, optimizer=optimizer, metrics=keras_metrics)
    total_params = model.count_params()
    size_mb      = sum(w.numpy().nbytes for w in model.weights) / 1024 ** 2
    print(f"Inception model — parameters: {total_params:,}  |  weight size: {size_mb:.2f} MB")
    print("Model compiled. Free mem:", psutil.virtual_memory())
    time.sleep(10)

    train_ds = (
        tf.data.Dataset.from_tensor_slices((X_train, y_train))
        .shuffle(buffer_size=min(10_000, X_train.shape[0]))
        .batch(BATCH_SIZE)
        .prefetch(tf.data.AUTOTUNE)
    )
    test_ds = (
        tf.data.Dataset.from_tensor_slices((X_test, y_test))
        .batch(BATCH_SIZE)
        .prefetch(tf.data.AUTOTUNE)
    )

    os.makedirs("./eval", exist_ok=True)
    checkpoint_filepath = os.path.join("./eval", model_str + "_best.weights.h5")

    mc        = tf.keras.callbacks.ModelCheckpoint(
        checkpoint_filepath, monitor="val_AUROC", mode="max",
        save_best_only=True, save_weights_only=True, verbose=1,
    )
    rlrop     = tf.keras.callbacks.ReduceLROnPlateau(
        monitor="val_AUROC", patience=3, factor=0.1, mode="max", verbose=1,
    )
    earlystop = tf.keras.callbacks.EarlyStopping(
        monitor="val_AUROC", patience=7, mode="max", restore_best_weights=False, verbose=1,
    )

    class WandbLogger(tf.keras.callbacks.Callback):
        def __init__(self):
            super().__init__()
            self._step = 0

        def on_epoch_end(self, epoch, logs=None):
            logs = logs or {}
            wandb.log({
                "epoch":       epoch,
                "train/loss":  logs.get("loss"),
                "train/AUROC": logs.get("AUROC"),
                "train/AUPRC": logs.get("AUPRC"),
                "val/loss":    logs.get("val_loss"),
                "val/AUROC":   logs.get("val_AUROC"),
                "val/AUPRC":   logs.get("val_AUPRC"),
            }, step=self._step)
            self._step += 1

    model.fit(
        train_ds,
        epochs=HP["epochs"],
        validation_data=test_ds,
        callbacks=[mc, rlrop, earlystop, WandbLogger()],
        verbose=1,
    )

    if os.path.exists(checkpoint_filepath):
        model.load_weights(checkpoint_filepath)
        print("Loaded best weights from:", checkpoint_filepath)

    global_step = HP["epochs"]
    metrics, all_pred_prob, thre = evaluate(model, X_test, y_test, df_test, global_step)

    print(f"\n{'='*60}")
    print("FINAL TEST RESULTS")
    print(f"{'='*60}")
    for k, v in metrics.items():
        print(f"  {k}: {v:.4f}" if isinstance(v, float) else f"  {k}: {v}")

    # Save per-sample test results
    all_gt = y_test.squeeze()
    out_df = df_test.reset_index(drop=True).copy()
    out_df["prob_MI"]    = all_pred_prob
    out_df["pred_label"] = (all_pred_prob > thre).astype(int)
    out_df["true_label"] = all_gt.astype(int)

    out_dir  = "AI-occluded-MI-ECG/reports/test_results/final_dataset"
    os.makedirs(out_dir, exist_ok=True)
    stem     = os.path.splitext(os.path.basename(args.test_labels))[0]
    out_path = os.path.join(out_dir, f"{stem}_inception_results.csv")
    out_df.to_csv(out_path, index=False)
    print(f"\nTest results saved to: {out_path}")

    # Save final weights and upload as W&B artifact
    os.makedirs("./models", exist_ok=True)
    final_weights_path = os.path.join("./models", model_str + ".weights.h5")
    model.save_weights(final_weights_path)
    print(f"Saved final weights to: {final_weights_path}")

    model_artifact = wandb.Artifact(
        "inception_final_model", type="model",
        description="Final Inception model weights (best val AUROC)",
    )
    model_artifact.add_file(final_weights_path)
    wandb.log_artifact(model_artifact)
    print("Final model weights uploaded to W&B as artifact")

    # UMAP of test-set latent space
    print("\nExtracting latent features for UMAP...")
    latent = extract_latent_features(model, X_test)

    print("Fitting UMAP...")
    reducer   = umap.UMAP(n_components=2, random_state=SEED)
    embedding = reducer.fit_transform(latent)

    y_test_flat = y_test.flatten().astype(int)
    fig, ax     = plt.subplots(figsize=(8, 6))

    if df_test is not None and "Indikasjon" in df_test.columns:
        indikasjon  = df_test.reset_index(drop=True)["Indikasjon"]
        ind_up      = indikasjon.str.upper()
        pos_mask    = y_test_flat == 1
        stemi_mask  = pos_mask & (ind_up == "STEMI").values
        nstemi_mask = pos_mask & ind_up.isin(["NSTEMI", "UAP"]).values
        other_mask  = pos_mask & ~stemi_mask & ~nstemi_mask
        neg_mask    = y_test_flat == 0

        ax.scatter(embedding[neg_mask, 0],              embedding[neg_mask, 1],
                   color="tab:blue",   label="Controls",                      alpha=0.6, s=10, linewidths=0)
        ax.scatter(embedding[nstemi_mask | other_mask, 0], embedding[nstemi_mask | other_mask, 1],
                   color="tab:red",    label="Emergent reperfusion — NSTEMI", alpha=0.6, s=10, linewidths=0)
        ax.scatter(embedding[stemi_mask, 0],            embedding[stemi_mask, 1],
                   color="tab:purple", label="Emergent reperfusion — STEMI",  alpha=0.6, s=10, linewidths=0)
    else:
        for label, color, name in [(0, "tab:blue", "Negative"), (1, "tab:red", "Positive (MI)")]:
            mask = y_test_flat == label
            ax.scatter(embedding[mask, 0], embedding[mask, 1],
                       color=color, label=name, alpha=0.6, s=10, linewidths=0)

    ax.set_title("UMAP — Test Set Latent Space")
    ax.set_xlabel("UMAP Feature 1")
    ax.set_ylabel("UMAP Feature 2")
    ax.legend(loc="best", markerscale=3, framealpha=0.7)
    plt.tight_layout()

    os.makedirs("./reports/figures/inception/", exist_ok=True)
    umap_path = "./reports/figures/inception/umap_inception_test.png"
    plt.savefig(umap_path, dpi=150)
    wandb.log({"umap_latent_test": wandb.Image(fig)}, step=global_step)
    plt.close(fig)
    print(f"Saved UMAP to {umap_path}")

    wandb.run.summary["final_AUROC"] = metrics.get("test/AUROC", 0)
    for k, v in metrics.items():
        wandb.run.summary[k] = v

    gc.collect()


# -----------------------------
# ENTRY POINT
# -----------------------------
def get_parser():
    parser = argparse.ArgumentParser()
    parser.add_argument("-l", "--train_labels", type=str, required=True)
    parser.add_argument("-t", "--test_labels",  type=str, required=True)
    parser.add_argument("-d", "--data_folder",  type=str, required=True)
    return parser


if __name__ == "__main__":
    args = get_parser().parse_args(sys.argv[1:])

    wandb.init(
        project=WANDB_PROJECT,
        name="inception_inference",
        tags=["inference", "inception"],
        config={"task": TASK, "dataset_date": DATASET_DATE, **HP},
    )

    train(args)
    wandb.finish()
