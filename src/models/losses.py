from typing import Optional, Sequence
from torch import Tensor
import torch
import torch.nn as nn
import torch.nn.functional as F
import tensorflow as tf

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
    def __init__(self, gamma_pos=2.0, gamma_neg=1.0, alpha=0.75, reduction='mean', label_smoothing=0.0):
        super().__init__()
        self.gamma_pos = gamma_pos
        self.gamma_neg = gamma_neg
        self.alpha = alpha
        self.reduction = reduction
        self.label_smoothing = label_smoothing

    def forward(self, inputs, targets):
        """
        inputs: raw logits (N, C)
        targets: binary labels (N, C)
        """
        probs = torch.sigmoid(inputs)
        targets = targets.float()

        # Smooth targets for the log-BCE term: 1 → 1-ε,  0 → ε
        # Focal weights still use hard labels so the asymmetric gamma/alpha
        # selection is unaffected by smoothing.
        if self.label_smoothing > 0:
            t_s = targets * (1 - self.label_smoothing) + (1 - targets) * self.label_smoothing
        else:
            t_s = targets

        log_bce = -(t_s * torch.log(probs + 1e-8) + (1 - t_s) * torch.log(1 - probs + 1e-8))

        focal_weight = torch.where(
            targets == 1,
            self.alpha       * (1 - probs) ** self.gamma_pos,
            (1 - self.alpha) * probs       ** self.gamma_neg,
        )

        loss = focal_weight * log_bce

        if self.reduction == 'mean':
            return loss.mean()
        elif self.reduction == 'sum':
            return loss.sum()
        else:
            return loss
        

import tensorflow as tf
import tensorflow.keras.backend as K

class AsymmetricFocalLoss_tensorflow(tf.keras.losses.Loss):
    def __init__(self, gamma_pos=1.0, gamma_neg=1.0, reduction="sum_over_batch_size", name="asymmetric_focal_loss"):
        super().__init__(reduction=reduction, name=name)  # Ensure reduction is a valid value
        self.gamma_pos = gamma_pos
        self.gamma_neg = gamma_neg

    def call(self, y_true, y_pred):
        y_pred = tf.clip_by_value(y_pred, 1e-8, 1.0 - 1e-8)  # Avoid log(0)
        pos_loss = (1 - y_pred) ** self.gamma_pos * tf.math.log(y_pred)
        neg_loss = y_pred ** self.gamma_neg * tf.math.log(1 - y_pred)
        loss = -y_true * pos_loss - (1 - y_true) * neg_loss
        return tf.reduce_mean(loss)  # Reduction applied


class AsymmetricFocalLossMultiLabel_tensorflow(tf.keras.losses.Loss):
    def __init__(self, gamma_pos=2.0, gamma_neg=1.0, alpha=0.5, reduction=tf.keras.losses.Reduction.AUTO, name="afl"):
        super().__init__(reduction=reduction, name=name)
        self.gamma_pos = gamma_pos
        self.gamma_neg = gamma_neg
        self.alpha = alpha

    def call(self, y_true, y_pred):
        """
        y_pred: raw logits (..., C)
        y_true: binary labels (..., C)
        """
        # Sigmoid
        probs = tf.nn.sigmoid(y_pred)
        y_true = tf.cast(y_true, tf.float32)

        # Positive and negative losses
        pos_loss = -self.alpha * tf.pow(1.0 - probs, self.gamma_pos) * tf.math.log(probs + 1e-8)
        neg_loss = -(1.0 - self.alpha) * tf.pow(probs, self.gamma_neg) * tf.math.log(1.0 - probs + 1e-8)

        # Select based on target value
        loss = tf.where(tf.equal(y_true, 1.0), pos_loss, neg_loss)

        return loss


class MultiClassFocalLoss(nn.Module):
    """
    Focal Loss supporting:
    - Binary and multi-class classification
    - One-hot encoded labels
    - Per-class alpha
    - Per-class gamma
    - Standard class weights (like CrossEntropyLoss)
    """

    def __init__(self,
                 alpha=None,              # scalar or Tensor[num_classes]
                 gamma=2.0,               # scalar or Tensor[num_classes]
                 weight=None,             # Tensor[num_classes]
                 reduction: str = 'mean',
                 ignore_index: int = -100):
        super().__init__()

        # Convert to tensors if needed
        if alpha is not None and not torch.is_tensor(alpha):
            alpha = torch.tensor(alpha, dtype=torch.float32)

        if gamma is not None and not torch.is_tensor(gamma):
            gamma = torch.tensor(gamma, dtype=torch.float32)

        if weight is not None and not torch.is_tensor(weight):
            weight = torch.tensor(weight, dtype=torch.float32)

        # Register buffers (move automatically with model.to(device))
        self.register_buffer("alpha", alpha if alpha is not None else None)
        self.register_buffer("gamma", gamma if gamma is not None else torch.tensor(2.0))
        self.register_buffer("weight", weight if weight is not None else None)

        self.reduction = reduction
        self.ignore_index = ignore_index

    def forward(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        # Convert one-hot to indices
        if y.ndim > 1 and y.shape[-1] > 1:
            y = torch.argmax(y, dim=-1)

        y = y.long()

        # -----------------------
        # Binary classification
        # -----------------------
        if x.ndim == 1 or (x.ndim == 2 and x.shape[1] == 1):
            x = x.view(-1)
            y = y.view(-1).float()

            log_p = F.logsigmoid(x)
            p = torch.exp(log_p)

            # gamma
            if self.gamma.ndim > 0:
                gamma_t = self.gamma[1] * y + self.gamma[0] * (1 - y)
            else:
                gamma_t = self.gamma

            # alpha
            if self.alpha is not None:
                alpha_t = self.alpha[1] * y + self.alpha[0] * (1 - y)
            else:
                alpha_t = 1.0

            # weight (class weight)
            if self.weight is not None:
                weight_t = self.weight[1] * y + self.weight[0] * (1 - y)
            else:
                weight_t = 1.0

            loss = -weight_t * alpha_t * (
                y * ((1 - p) ** gamma_t) * log_p +
                (1 - y) * (p ** gamma_t) * torch.log(1 - p + 1e-8)
            )

        # -----------------------
        # Multi-class
        # -----------------------
        else:
            if x.ndim > 2:
                c = x.shape[1]
                x = x.permute(0, *range(2, x.ndim), 1).reshape(-1, c)
                y = y.view(-1)

            valid_mask = y != self.ignore_index
            x = x[valid_mask]
            y = y[valid_mask]

            log_p = F.log_softmax(x, dim=-1)
            pt = torch.exp(log_p[torch.arange(len(x), device=x.device), y])
            pt = torch.clamp(pt, min=1e-6, max=1.0)

            # gamma
            if self.gamma.ndim > 0:
                gamma_t = self.gamma[y]
            else:
                gamma_t = self.gamma

            # alpha
            if self.alpha is not None:
                alpha_t = self.alpha[y]
            else:
                alpha_t = 1.0

            # class weight
            if self.weight is not None:
                weight_t = self.weight[y]
            else:
                weight_t = 1.0

            loss = -weight_t * alpha_t * ((1 - pt) ** gamma_t) * torch.log(pt + 1e-8)

        # -----------------------
        # Reduction
        # -----------------------
        if self.reduction == 'mean':
            return loss.mean()
        elif self.reduction == 'sum':
            return loss.sum()
        else:
            return loss


class MultiClassFocalLoss_old(nn.Module):
    """
    Focal Loss that supports:
    - Binary and multi-class classification
    - One-hot encoded labels
    """

    def __init__(self,
                 alpha=None,
                 gamma: float = 2.0,
                 reduction: str = 'mean',
                 ignore_index: int = -100):
        super().__init__()
        self.gamma = gamma
        self.reduction = reduction
        self.ignore_index = ignore_index

        if alpha is not None and not torch.is_tensor(alpha):
            alpha = torch.tensor(alpha, dtype=torch.float32)
        self.alpha = alpha

    def forward(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        # Convert one-hot to class indices if needed
        if y.ndim > 1 and y.shape[-1] > 1:
            y = torch.argmax(y, dim=-1)

        y = y.long()

        # Binary classification case
        if x.ndim == 1 or (x.ndim == 2 and x.shape[1] == 1):
            x = x.view(-1)
            y = y.view(-1).float()
            log_p = F.logsigmoid(x)
            p = torch.exp(log_p)

            loss = -y * ((1 - p) ** self.gamma) * log_p \
                   - (1 - y) * (p ** self.gamma) * torch.log(1 - p + 1e-8)

        else:
            # Multi-class case
            if x.ndim > 2:
                c = x.shape[1]
                x = x.permute(0, *range(2, x.ndim), 1).reshape(-1, c)
                y = y.view(-1)

            log_p = F.log_softmax(x, dim=-1)
            ce = F.nll_loss(log_p, y, reduction='none', ignore_index=self.ignore_index)
            log_pt = log_p[torch.arange(len(x), device=x.device), y]
            pt = torch.exp(log_pt)
            loss = (1 - pt) ** self.gamma * ce

        if self.reduction == 'mean':
            return loss.mean()
        elif self.reduction == 'sum':
            return loss.sum()
        else:
            return loss
        

# Sebastian Raschka 2020-2021
# coral_pytorch (Modified to include Focal Loss by [Your Name], 2025)
# Author: Sebastian Raschka <sebastianraschka.com>
#
# License: MIT



def coral_focal_loss(
    logits,
    levels,
    importance_weights=None,
    reduction='mean',
    gamma=0.0,
    alpha=None,
    label_smoothing=0.0,
):
    """Computes the CORAL loss with optional per-class Focal Loss weighting.

    References
    ----------
    - Cao, Mirjalili, and Raschka (2020)
      *Rank Consistent Ordinal Regression for Neural Networks
       with Application to Age Estimation*
      Pattern Recognition Letters, https://doi.org/10.1016/j.patrec.2020.11.008
    - Lin et al. (2017) *Focal Loss for Dense Object Detection*, ICCV.

    Parameters
    ----------
    logits : torch.Tensor, shape (num_examples, num_classes-1)
        Outputs of the CORAL layer.

    levels : torch.Tensor, shape (num_examples, num_classes-1)
        True labels represented as extended binary vectors
        (via `coral_pytorch.dataset.levels_from_labelbatch`).

    importance_weights : torch.Tensor, shape (num_classes-1,), optional
        Per-threshold scaling of the total loss contribution, applied
        independently of focal weighting. Useful for coarsely up- or
        down-weighting a threshold regardless of example difficulty.

    reduction : {'mean', 'sum', None}
        'mean'  – return the mean loss over examples (default).
        'sum'   – return the summed loss over examples.
        None    – return a vector of shape (num_examples,).

    gamma : float or torch.Tensor, shape (num_classes-1,)
        Focal focusing parameter.
        - scalar  : same gamma applied to every threshold.
        - 1-D tensor of length (num_classes-1): per-threshold gamma.
        Higher values suppress easy (well-classified) examples more
        aggressively, directing gradient signal toward hard examples.
        Set to 0 to recover vanilla CORAL loss.

    alpha : float, torch.Tensor shape (num_classes-1,), or None
        Positive-vs-negative balancing factor.
        - None    : no rebalancing; pos and neg weighted equally (default).
        - scalar  : same alpha applied to every threshold.
                    alpha weights positive examples (level=1),
                    (1-alpha) weights negative examples (level=0).
                    alpha=0.5 is equivalent to None.
        - 1-D tensor of length (num_classes-1): per-threshold alpha,
                    allowing independent pos/neg rebalancing at each
                    ordinal boundary.

        Combined with gamma, the three per-threshold controls are
        orthogonal:
            gamma              – suppress easy examples
            alpha              – rebalance pos/neg ratio
            importance_weights – scale overall threshold contribution

    Returns
    -------
    loss : torch.Tensor
        Scalar if reduction is 'mean' or 'sum'; shape (num_examples,)
        if reduction is None.

    Examples
    --------
    >>> # Uniform settings (vanilla CORAL)
    >>> loss = coral_focal_loss(logits, levels)

    >>> # Scalar focal, no alpha
    >>> loss = coral_focal_loss(logits, levels, gamma=2.0)

    >>> # Per-threshold focal + per-threshold alpha
    >>> gamma = torch.tensor([2.0, 1.0, 2.0, 2.5])
    >>> alpha = torch.tensor([0.5, 0.3, 0.7, 0.5])
    >>> loss = coral_focal_loss(logits, levels, gamma=gamma, alpha=alpha)
    """
    # Normalize inputs — accept lists/tuples in addition to tensors and scalars
    if isinstance(gamma, (list, tuple)):
        gamma = torch.tensor(gamma, dtype=torch.float32, device=logits.device)
    if isinstance(alpha, (list, tuple)):
        alpha = torch.tensor(alpha, dtype=torch.float32, device=logits.device)
    if isinstance(importance_weights, (list, tuple)):
        importance_weights = torch.tensor(importance_weights, dtype=torch.float32, device=logits.device)

    # Also handle the case where they're tensors on the wrong device
    if isinstance(gamma, torch.Tensor):
        gamma = gamma.to(logits.device)
    if isinstance(alpha, torch.Tensor):
        alpha = alpha.to(logits.device)
    if isinstance(importance_weights, torch.Tensor):
        importance_weights = importance_weights.to(logits.device)

    if logits.shape != levels.shape:
        raise ValueError(
            f"logits {logits.shape} and levels {levels.shape} must match in shape."
        )

    num_thresholds = logits.shape[1]

    # validate & reshape gamma
    if isinstance(gamma, torch.Tensor):
        if gamma.shape != (num_thresholds,):
            raise ValueError(
                f"gamma tensor must have shape (num_classes-1,) = ({num_thresholds},), "
                f"got {gamma.shape}."
            )
        gamma = gamma.unsqueeze(0)  # (1, num_classes-1) → broadcasts over batch

    #  validate & reshape alpha 
    if isinstance(alpha, torch.Tensor):
        if alpha.shape != (num_thresholds,):
            raise ValueError(
                f"alpha tensor must have shape (num_classes-1,) = ({num_thresholds},), "
                f"got {alpha.shape}."
            )
        alpha = alpha.unsqueeze(0)  # (1, num_classes-1) → broadcasts over batch

    # probabilities
    prob_pos = torch.sigmoid(logits)

    # focal modulation
    focal_pos = (1.0 - prob_pos) ** gamma   # downweight easy positives
    focal_neg = prob_pos ** gamma           # downweight easy negatives

    # alpha weighting 
    # Works whether alpha is None, a scalar float, or a (1, num_classes-1) tensor.
    if alpha is not None:
        alpha_t = alpha * levels + (1.0 - alpha) * (1.0 - levels)
    else:
        alpha_t = 1.0

    #  log probabilities
    log_sigmoid     = F.logsigmoid(logits)
    log_sigmoid_neg = F.logsigmoid(-logits)

    # Label smoothing: soft targets for log-BCE; hard levels for focal selection.
    if label_smoothing > 0:
        lev_s = levels * (1 - label_smoothing) + (1 - levels) * label_smoothing
    else:
        lev_s = levels

    # per-element loss: focal weight chosen by hard level, log-BCE uses soft target
    focal_weight = levels * focal_pos + (1 - levels) * focal_neg
    term = focal_weight * (lev_s * log_sigmoid + (1 - lev_s) * log_sigmoid_neg)

    term *= alpha_t

    if importance_weights is not None:
        term *= importance_weights  # (num_classes-1,) broadcasts over batch

    val = -torch.sum(term, dim=1)  # (num_examples,)

    # reduction
    if reduction == 'mean':
        return torch.mean(val)
    elif reduction == 'sum':
        return torch.sum(val)
    elif reduction is None:
        return val
    else:
        raise ValueError(f"Invalid reduction: {reduction!r}. Use 'mean', 'sum', or None.")


class CoralFocalLoss(torch.nn.Module):
    def __init__(self, reduction='mean', gamma=0.0, alpha=None, importance_weights=None, label_smoothing=0.0):
        super().__init__()
        self.reduction = reduction
        self.gamma = gamma
        self.alpha = alpha
        self.label_smoothing = label_smoothing
        # Register as buffer so it moves with .to(device) / .cuda() automatically
        if importance_weights is not None:
            self.register_buffer('importance_weights', importance_weights)
        else:
            self.importance_weights = None

    @staticmethod
    def _to_tensor_or_scalar(val):
        """Convert lists/tuples to float tensors; leave scalars and None as-is."""
        if isinstance(val, (list, tuple)):
            return torch.tensor(val, dtype=torch.float32)
        return val

    def forward(self, logits, levels, importance_weights=None):
        # Per-call weights override instance weights if provided
        iw = importance_weights if importance_weights is not None else self.importance_weights
        return coral_focal_loss(
            logits=logits,
            levels=levels,
            importance_weights=iw,
            reduction=self.reduction,
            gamma=self.gamma,
            alpha=self.alpha,
            label_smoothing=self.label_smoothing,
        )


def old_coral_focal_loss(logits, levels, importance_weights=None, reduction='mean',
                     gamma=0.0, alpha=None):
    """Computes the CORAL loss with optional Focal Loss weighting.

    References:
        - Cao, Mirjalili, and Raschka (2020)
          *Rank Consistent Ordinal Regression for Neural Networks
           with Application to Age Estimation*
          Pattern Recognition Letters, https://doi.org/10.1016/j.patrec.2020.11.008
        - Lin et al. (2017) *Focal Loss for Dense Object Detection*, ICCV.

    Parameters
    ----------
    logits : torch.tensor, shape (num_examples, num_classes-1)
        Outputs of the CORAL layer.

    levels : torch.tensor, shape (num_examples, num_classes-1)
        True labels represented as extended binary vectors
        (via `coral_pytorch.dataset.levels_from_labelbatch`).

    importance_weights : torch.tensor, shape (num_classes-1,) (default=None)
        Optional weights for the different labels in levels.

    reduction : str or None (default='mean')
        If 'mean' or 'sum', returns the averaged or summed loss value across
        all data points. If None, returns vector of shape (num_examples,)

    gamma : float (default=0.0)
        Focusing parameter for focal loss. Set to 0 to disable focal weighting.

    alpha : float or None (default=None)
        Balancing factor between positive and negative samples.
        If None, both are weighted equally.

    Returns
    -------
    loss : torch.tensor
        A scalar (if reduction='mean' or 'sum') or vector of shape (num_examples,).
    """

    if logits.shape != levels.shape:
        raise ValueError(f"logits {logits.shape} and levels {levels.shape} must match in shape.")

    # Probabilities for positive and negative classes
    prob_pos = torch.sigmoid(logits)
    prob_neg = 1.0 - prob_pos

    # Focal modulation factors
    focal_pos = (1.0 - prob_pos) ** gamma
    focal_neg = (prob_pos) ** gamma

    # Optional alpha weighting
    if alpha is not None:
        alpha_t = alpha * levels + (1 - alpha) * (1 - levels)
    else:
        alpha_t = 1.0

    # Compute log probabilities
    log_sigmoid = F.logsigmoid(logits)
    log_sigmoid_neg = F.logsigmoid(-logits)

    # Combine CORAL and Focal terms
    term1 = (levels * focal_pos * log_sigmoid +
             (1 - levels) * focal_neg * log_sigmoid_neg)

    # Apply importance weights and alpha
    term1 *= alpha_t
    if importance_weights is not None:
        term1 *= importance_weights

    val = -torch.sum(term1, dim=1)

    if reduction == 'mean':
        return torch.mean(val)
    elif reduction == 'sum':
        return torch.sum(val)
    elif reduction is None:
        return val
    else:
        raise ValueError(f'Invalid reduction: {reduction}')
    
class oldCoralFocalLoss(torch.nn.Module):
    """CORAL loss with optional Focal Loss weighting.

    Example:
    --------
    >>> import torch
    >>> levels = torch.tensor([[1., 1., 0., 0.],
    ...                        [1., 0., 0., 0.],
    ...                        [1., 1., 1., 1.]])
    >>> logits = torch.tensor([[2.1, 1.8, -2.1, -1.8],
    ...                        [1.9, -1., -1.5, -1.3],
    ...                        [1.9, 1.8, 1.7, 1.6]])
    >>> loss_fn = CoralFocalLoss(gamma=2.0, alpha=0.25)
    >>> loss_fn(logits, levels)
    tensor(0.3087)
    """

    def __init__(self, reduction='mean', gamma=0.0, alpha=None):
        super().__init__()
        self.reduction = reduction
        self.gamma = gamma
        self.alpha = alpha

    def forward(self, logits, levels, importance_weights=None):
        return coral_focal_loss(
            logits=logits,
            levels=levels,
            importance_weights=importance_weights,
            reduction=self.reduction,
            gamma=self.gamma,
            alpha=self.alpha
        )