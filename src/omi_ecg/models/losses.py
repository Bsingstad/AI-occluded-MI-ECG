"""Focal losses for the three heads. With their default options they equal the standard loss of each head.

The focal factor (1 - p)^gamma is computed from log-probabilities. This gives the same value as the direct
formula, but its gradient stays finite when p rounds to 1 and gamma is below 1.
"""

import torch
import torch.nn.functional as F


def binary_focal_loss(logits, targets, gamma_positive=0.0, gamma_negative=0.0, alpha=None, class_weights=None):
    """Asymmetric focal loss. `alpha` weights the positive class and 1 - alpha the negative class.

    `class_weights` ([negative, positive]) instead gives a weighted mean, as in nn.CrossEntropyLoss(weight=...).
    """
    if alpha is not None and class_weights is not None:
        raise ValueError("Use alpha or class_weights for the binary head, not both")
    log_p, log_not_p = F.logsigmoid(logits), F.logsigmoid(-logits)
    positive = torch.exp(gamma_positive * log_not_p) * log_p
    negative = torch.exp(gamma_negative * log_p) * log_not_p
    if alpha is not None:
        positive, negative = alpha * positive, (1 - alpha) * negative
    loss = -torch.where(targets == 1, positive, negative)
    return _weighted_mean(loss, targets.long(), class_weights)


def categorical_focal_loss(logits, classes, gamma=0.0, class_weights=None):
    """Focal cross-entropy. With gamma = 0 this is nn.CrossEntropyLoss(weight=class_weights)."""
    log_p = F.log_softmax(logits, dim=1).gather(1, classes.unsqueeze(1)).squeeze(1)
    loss = -((1 - log_p.exp()).clamp_min(1e-7) ** gamma) * log_p
    return _weighted_mean(loss, classes, class_weights)


def _weighted_mean(loss, classes, class_weights):
    """Mean loss, with every ECG weighted by the weight of its class: sum(weight * loss) / sum(weight)."""
    if class_weights is None:
        return loss.mean()
    if isinstance(class_weights, str):
        raise ValueError(f"class_weights: {class_weights} must first be turned into numbers from the training "
                         "classes (see use_balanced_class_weights)")
    weights = loss.new_tensor(class_weights)[classes]
    return (weights * loss).sum() / weights.sum()


def coral_focal_loss(logits, levels, gamma=0.0, alpha=None, threshold_weights=None):
    """CORAL loss with optional focal weighting. With the default options it is the plain CORAL loss.

    `levels` holds one 0/1 target per threshold: is the true class above it? `gamma`, `alpha` and
    `threshold_weights` can be one number or a list with one value per threshold.
    """
    log_p, log_not_p = F.logsigmoid(logits), F.logsigmoid(-logits)
    gamma = logits.new_tensor(gamma)
    loss = -(levels * torch.exp(gamma * log_not_p) * log_p + (1 - levels) * torch.exp(gamma * log_p) * log_not_p)
    if alpha is not None:
        alpha = logits.new_tensor(alpha)
        loss = loss * (alpha * levels + (1 - alpha) * (1 - levels))
    if threshold_weights is not None:
        loss = loss * logits.new_tensor(threshold_weights)
    return loss.sum(dim=1).mean()
