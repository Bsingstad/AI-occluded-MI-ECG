"""Privileged-information InceptionTime: troponin steers ECG features at
training time, ECG-only at inference.

Motivation
----------
Troponin is the reference biomarker for myocardial infarction but is not
available (or not yet resulted) when an ECG-only model must act. This module
implements *learning with privileged information* (LUPI): a high-sensitivity
troponin value is fused into an InceptionTime backbone during training to shape
its representation, while inference runs on the 12-lead ECG alone.

Mechanism (see the project notes / README discussion)
----------------------------------------------------
1. A small MLP encodes troponin -> ``z_real`` (an embedding).
2. ``z_real`` conditions the last inception feature map ``H`` two ways:
   - FiLM: ``H <- (1 + gamma) * H + beta`` with ``(gamma, beta) = FiLM(z)``.
   - Conditioned attention pooling: ``z`` is the query over the time axis,
     replacing plain global average pooling. This is the "attention steering".
3. A *hallucination head* predicts ``z_hall`` from the ECG features (GAP(H))
   and is trained to match ``stop_grad(z_real)`` (cross-modal hallucination,
   Hoffman et al. 2016).
4. Scheduled sampling: during training the conditioning vector is
   ``z_cond = use_hall * stop_grad(z_hall) + (1 - use_hall) * z_real`` where
   ``use_hall = 1`` whenever troponin is missing, and otherwise is drawn
   Bernoulli(p_t) with ``p_t`` ramping ``0 -> hall_prob_max``. This closes the
   train/inference gap and stops the model from depending on real troponin.
5. Optional privileged self-distillation (Lopez-Paz et al. 2016): a teacher
   forward pass with ``z_real`` supplies a soft target for the student
   (``distill_weight`` / ``kl_weight``; both default to 0).

Missing troponin at training time
---------------------------------
Handled by the per-sample availability mask ``m in {0, 1}``:
- ``m = 0`` samples always use the hallucinated query, contribute the ordinary
  classification loss, and are excluded from the hallucination (and teacher)
  losses. ``tf.math.divide_no_nan`` guards batches with no troponin at all.

At inference (:meth:`PrivilegedInceptionModel.call`) the model takes a bare ECG
array and always uses ``z_hall`` -- no troponin input, same forward graph.

References
----------
- Vapnik & Vashist (2009), "A new learning paradigm: Learning using privileged
  information".
- Lopez-Paz et al. (2016), "Unifying distillation and privileged information".
- Hoffman, Gupta & Darrell (2016), "Learning with side information through
  modality hallucination".
- Perez et al. (2018), "FiLM: Visual Reasoning with a General Conditioning
  Layer".
"""

import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow.keras import layers, Model


# ---------------------------------------------------------------------------
# InceptionTime primitives -- kept in sync with src/models/model.py
# (inlined here so this module has no coral_ordinal / heavy import chain).
# ---------------------------------------------------------------------------
def _inception_module(input_tensor, stride=1, activation="linear", use_bottleneck=True,
                      kernel_size=40, bottleneck_size=32, nb_filters=32, parallel_b=3):
    if use_bottleneck and int(input_tensor.shape[-1]) > 1:
        input_inception = layers.Conv1D(filters=bottleneck_size, kernel_size=1,
                                        padding="same", activation=activation,
                                        use_bias=False)(input_tensor)
    else:
        input_inception = input_tensor

    kernel_size_s = [kernel_size // (2 ** i) for i in range(parallel_b)]

    conv_list = []
    for ks in kernel_size_s:
        conv_list.append(layers.Conv1D(filters=nb_filters, kernel_size=ks, strides=stride,
                                       padding="same", activation=activation,
                                       use_bias=False)(input_inception))

    max_pool_1 = layers.MaxPool1D(pool_size=3, strides=stride, padding="same")(input_tensor)
    conv_6 = layers.Conv1D(filters=nb_filters, kernel_size=1, padding="same",
                           activation=activation, use_bias=False)(max_pool_1)
    conv_list.append(conv_6)

    x = layers.Concatenate(axis=2)(conv_list)
    x = layers.BatchNormalization()(x)
    x = layers.Activation("relu")(x)
    return x


def _shortcut_layer(input_tensor, out_tensor):
    shortcut_y = layers.Conv1D(filters=int(out_tensor.shape[-1]), kernel_size=1,
                               padding="same", use_bias=False)(input_tensor)
    shortcut_y = layers.BatchNormalization()(shortcut_y)
    x = layers.Add()([shortcut_y, out_tensor])
    x = layers.Activation("relu")(x)
    return x


# ---------------------------------------------------------------------------
# Troponin feature construction (from the label CSV)
# ---------------------------------------------------------------------------
def build_troponin_features(df, cols, stats=None):
    """Turn troponin columns of a label dataframe into model inputs.

    Parameters
    ----------
    df : pd.DataFrame
        Label rows, already aligned with the ECG array (post inclusion/exclusion).
    cols : sequence of str
        Candidate troponin column names, most informative first. The *first*
        column that exists defines the per-sample availability mask ``m``.
    stats : dict or None
        Standardisation stats from the training fold. Pass ``None`` for the
        training fold (stats are computed and returned); pass the returned dict
        for validation/test so the same transform is applied.

    Returns
    -------
    feats : np.ndarray, shape (N, 2 * k)
        ``[standardised log1p(value) per column]  ++  [observed bit per column]``.
        Missing values are set to 0 (the post-standardisation mean).
    m : np.ndarray, shape (N, 1)
        1.0 where the primary troponin column is observed, else 0.0.
    stats : dict
        ``{"mean": (k,), "std": (k,), "cols": [...]}`` -- feed back for val/test.
    """
    n = len(df)
    present = [c for c in cols if c in df.columns]

    if not present:
        print(f"[troponin] WARNING: none of {list(cols)} found in label columns "
              f"-> training ECG-only (all troponin treated as missing).")
        k = max(1, len(cols))
        return (np.zeros((n, 2 * k), dtype="float32"),
                np.zeros((n, 1), dtype="float32"),
                stats or {"mean": np.zeros(k), "std": np.ones(k), "cols": []})

    raw = np.stack(
        [pd.to_numeric(df[c], errors="coerce").to_numpy(dtype="float64") for c in present],
        axis=1,
    )  # (n, k)
    obs = np.isfinite(raw).astype("float32")               # (n, k)
    logv = np.log1p(np.clip(raw, a_min=0.0, a_max=None))   # NaN stays NaN

    if stats is None or not stats.get("cols"):
        masked = np.where(obs > 0, logv, np.nan)
        with np.errstate(invalid="ignore"):
            mean = np.nanmean(masked, axis=0)
            std = np.nanstd(masked, axis=0)
        mean = np.where(np.isfinite(mean), mean, 0.0)
        std = np.where(np.isfinite(std) & (std > 1e-6), std, 1.0)
        stats = {"mean": mean, "std": std, "cols": present}

    mean = np.asarray(stats["mean"], dtype="float64")
    std = np.asarray(stats["std"], dtype="float64")
    z = (logv - mean) / std
    z = np.where(obs > 0, z, 0.0).astype("float32")

    feats = np.concatenate([z, obs], axis=1).astype("float32")   # (n, 2k)
    m = (obs[:, [0]] > 0).astype("float32")                      # (n, 1)
    return feats, m, stats


# ---------------------------------------------------------------------------
# Loss helpers (element-wise so they can be masked per sample)
# ---------------------------------------------------------------------------
def _asymmetric_focal_elementwise(y_true, y_pred, gamma_pos, gamma_neg):
    """Per-sample asymmetric focal loss, matching AsymmetricFocalLoss_tensorflow."""
    y_pred = tf.clip_by_value(y_pred, 1e-8, 1.0 - 1e-8)
    pos = tf.pow(1.0 - y_pred, gamma_pos) * tf.math.log(y_pred)
    neg = tf.pow(y_pred, gamma_neg) * tf.math.log(1.0 - y_pred)
    return -y_true * pos - (1.0 - y_true) * neg          # same shape as y_true


def _binary_kl(p_teacher, p_student):
    """Per-sample KL( Bernoulli(p_teacher) || Bernoulli(p_student) )."""
    pt = tf.clip_by_value(p_teacher, 1e-6, 1.0 - 1e-6)
    ps = tf.clip_by_value(p_student, 1e-6, 1.0 - 1e-6)
    return pt * tf.math.log(pt / ps) + (1.0 - pt) * tf.math.log((1.0 - pt) / (1.0 - ps))


# ---------------------------------------------------------------------------
# Backbone: InceptionTime feature extractor (up to, not including, GAP)
# ---------------------------------------------------------------------------
def build_inception_feature_extractor(input_shape, depth=6, use_residual=True,
                                      kernel_size=40, bottleneck_size=32,
                                      nb_filters=32, parallel_b=3):
    """Same body as ``build_inception_model`` but returns the pre-GAP feature map."""
    inp = layers.Input(input_shape)
    x = inp
    if input_shape[0] > 1000:
        x = layers.Conv1D(64, kernel_size=4, strides=4, name="stem_conv")(x)
        x = layers.LayerNormalization(epsilon=1e-6, name="stem_layernorm")(x)
    input_res = x
    for d in range(depth):
        x = _inception_module(x, kernel_size=kernel_size, bottleneck_size=bottleneck_size,
                              nb_filters=nb_filters, parallel_b=parallel_b)
        if use_residual and d % 3 == 2:
            x = _shortcut_layer(input_res, x)
            input_res = x
    return Model(inp, x, name="inception_feature_extractor")


# ---------------------------------------------------------------------------
# The privileged model
# ---------------------------------------------------------------------------
class PrivilegedInceptionModel(tf.keras.Model):
    """InceptionTime with troponin-conditioned FiLM + attention pooling and a
    hallucination branch so inference is ECG-only.

    ``fit`` expects batches of ``((ecg, trop, m), y)``:
      - ``ecg``  : (B, T, 12) float
      - ``trop`` : (B, trop_dim) float  (from :func:`build_troponin_features`)
      - ``m``    : (B, 1) float in {0, 1}  troponin-available mask
      - ``y``    : (B, 1) float binary label

    ``predict`` / ``call`` accept a bare ``ecg`` array (or the 3-tuple, whose
    troponin part is ignored) and return the sigmoid probability.
    """

    def __init__(self, input_shape, trop_dim, *, depth=6, use_residual=True,
                 kernel_size=40, bottleneck_size=32, nb_filters=32, parallel_b=3,
                 embed_dim=64, use_film=True, concat_gap=True,
                 gamma_pos=1.0, gamma_neg=1.0,
                 hall_weight=1.0, distill_weight=0.0, kl_weight=0.0,
                 hall_prob_max=0.5, hall_warmup_steps=1000,
                 name="privileged_inception", **kwargs):
        super().__init__(name=name, **kwargs)

        self.backbone = build_inception_feature_extractor(
            input_shape, depth=depth, use_residual=use_residual,
            kernel_size=kernel_size, bottleneck_size=bottleneck_size,
            nb_filters=nb_filters, parallel_b=parallel_b,
        )
        feat_channels = self.backbone.output_shape[-1]

        self.gap = layers.GlobalAveragePooling1D(name="feature_vector")
        self.trop_encoder = tf.keras.Sequential(
            [layers.Dense(64, activation="gelu"), layers.Dense(embed_dim)],
            name="trop_encoder",
        )
        self.hall_head = tf.keras.Sequential(
            [layers.Dense(64, activation="gelu"), layers.Dense(embed_dim)],
            name="hall_head",
        )
        self.use_film = use_film
        if use_film:
            self.film_gen = layers.Dense(2 * feat_channels, name="film_gen")
        self.attn_key = layers.Conv1D(embed_dim, 1, name="attn_key")
        self.attn_val = layers.Conv1D(embed_dim, 1, name="attn_val")
        self.concat_gap = concat_gap
        self.classifier = layers.Dense(1, activation="sigmoid", name="classifier")

        self.embed_dim = embed_dim
        self._attn_scale = float(embed_dim) ** 0.5
        self.gamma_pos = float(gamma_pos)
        self.gamma_neg = float(gamma_neg)
        self.hall_weight = float(hall_weight)
        self.distill_weight = float(distill_weight)
        self.kl_weight = float(kl_weight)
        self.hall_prob_max = float(hall_prob_max)
        self.hall_warmup_steps = float(max(1, int(hall_warmup_steps)))
        self.hall_steps = tf.Variable(0.0, trainable=False, name="hall_steps")

        self.loss_tracker = tf.keras.metrics.Mean(name="loss")
        self.cls_loss_tracker = tf.keras.metrics.Mean(name="cls_loss")
        self.hall_loss_tracker = tf.keras.metrics.Mean(name="hall_loss")
        self.auroc = tf.keras.metrics.AUC(curve="ROC", name="AUROC")
        self.auprc = tf.keras.metrics.AUC(curve="PR", name="AUPRC")

    # -- internal pieces ---------------------------------------------------
    def _encode_ecg(self, ecg, training):
        H = self.backbone(ecg, training=training)
        gap = self.gap(H)
        z_hall = self.hall_head(gap, training=training)
        return H, gap, z_hall

    def _pool(self, H, z, training):
        """Condition H on z (FiLM) then z-queried attention pooling over time."""
        if self.use_film:
            gb = self.film_gen(z)
            gamma, beta = tf.split(gb, 2, axis=-1)
            H = H * (1.0 + tf.expand_dims(gamma, 1)) + tf.expand_dims(beta, 1)
        K = self.attn_key(H, training=training)          # (B, T, d)
        V = self.attn_val(H, training=training)          # (B, T, d)
        scores = tf.einsum("btd,bd->bt", K, z) / self._attn_scale
        attn = tf.nn.softmax(scores, axis=1)             # (B, T)
        pooled = tf.einsum("bt,btd->bd", attn, V)        # (B, d)
        return pooled, attn

    def _head(self, H, gap, z, training):
        pooled, attn = self._pool(H, z, training)
        feat = tf.concat([pooled, gap], axis=-1) if self.concat_gap else pooled
        return self.classifier(feat), attn

    # -- inference -------------------------------------------------------
    def call(self, inputs, training=False):
        ecg = inputs[0] if isinstance(inputs, (list, tuple)) else inputs
        H, gap, z_hall = self._encode_ecg(ecg, training=False)
        prob, _ = self._head(H, gap, z_hall, training=False)
        return prob

    # -- training ------------------------------------------------------
    def train_step(self, data):
        x, y = data[0], data[1]
        ecg, trop, m = x
        y = tf.cast(y, tf.float32)
        m = tf.cast(tf.reshape(m, (-1, 1)), tf.float32)
        m_sum = tf.reduce_sum(m)

        with tf.GradientTape() as tape:
            H = self.backbone(ecg, training=True)
            gap = self.gap(H)
            z_real = self.trop_encoder(trop, training=True)
            z_hall = self.hall_head(gap, training=True)

            # scheduled sampling: use hallucinated query when troponin missing,
            # or with probability p_t that ramps 0 -> hall_prob_max.
            frac = tf.clip_by_value(self.hall_steps / self.hall_warmup_steps, 0.0, 1.0)
            p_hall = self.hall_prob_max * frac
            s = tf.cast(tf.random.uniform(tf.shape(m)) < p_hall, tf.float32)
            use_hall = tf.maximum(1.0 - m, s)                       # (B, 1) in {0,1}
            z_cond = use_hall * tf.stop_gradient(z_hall) + (1.0 - use_hall) * z_real

            prob, _ = self._head(H, gap, z_cond, training=True)
            cls_loss = tf.reduce_mean(
                _asymmetric_focal_elementwise(y, prob, self.gamma_pos, self.gamma_neg)
            )

            hall_vec = tf.reduce_sum(
                tf.square(z_hall - tf.stop_gradient(z_real)), axis=-1, keepdims=True
            )
            hall_loss = tf.math.divide_no_nan(tf.reduce_sum(m * hall_vec), m_sum)

            total = cls_loss + self.hall_weight * hall_loss

            if self.distill_weight > 0.0 or self.kl_weight > 0.0:
                prob_t, _ = self._head(H, gap, z_real, training=True)
                t_cls = tf.math.divide_no_nan(
                    tf.reduce_sum(
                        m * _asymmetric_focal_elementwise(
                            y, prob_t, self.gamma_pos, self.gamma_neg)
                    ),
                    m_sum,
                )
                kl = tf.math.divide_no_nan(
                    tf.reduce_sum(m * _binary_kl(tf.stop_gradient(prob_t), prob)), m_sum
                )
                total += self.distill_weight * t_cls + self.kl_weight * kl

        grads = tape.gradient(total, self.trainable_variables)
        self.optimizer.apply_gradients(zip(grads, self.trainable_variables))
        self.hall_steps.assign_add(1.0)

        self.loss_tracker.update_state(total)
        self.cls_loss_tracker.update_state(cls_loss)
        self.hall_loss_tracker.update_state(hall_loss)
        self.auroc.update_state(y, prob)
        self.auprc.update_state(y, prob)
        return {mm.name: mm.result() for mm in self.metrics}

    def test_step(self, data):
        x, y = data[0], data[1]
        ecg = x[0] if isinstance(x, (list, tuple)) else x
        y = tf.cast(y, tf.float32)
        H, gap, z_hall = self._encode_ecg(ecg, training=False)
        prob, _ = self._head(H, gap, z_hall, training=False)
        cls_loss = tf.reduce_mean(
            _asymmetric_focal_elementwise(y, prob, self.gamma_pos, self.gamma_neg)
        )
        self.loss_tracker.update_state(cls_loss)
        self.auroc.update_state(y, prob)
        self.auprc.update_state(y, prob)
        return {mm.name: mm.result()
                for mm in (self.loss_tracker, self.auroc, self.auprc)}

    @property
    def metrics(self):
        return [self.loss_tracker, self.cls_loss_tracker, self.hall_loss_tracker,
                self.auroc, self.auprc]

    # -- attention read-out (for interpretability / attention distillation) --
    def attention_maps(self, ecg):
        """Return the ECG-only temporal attention weights, shape (B, T)."""
        H, gap, z_hall = self._encode_ecg(ecg, training=False)
        _, attn = self._head(H, gap, z_hall, training=False)
        return attn


def build_privileged_inception_model(input_shape, trop_dim, **kwargs):
    """Instantiate and build :class:`PrivilegedInceptionModel` (uncompiled)."""
    model = PrivilegedInceptionModel(input_shape=input_shape, trop_dim=trop_dim, **kwargs)
    dummy = (
        tf.zeros((1,) + tuple(input_shape), dtype=tf.float32),
        tf.zeros((1, trop_dim), dtype=tf.float32),
        tf.zeros((1, 1), dtype=tf.float32),
    )
    _ = model(dummy, training=False)
    return model
