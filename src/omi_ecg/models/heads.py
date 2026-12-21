"""Classification heads: binary, categorical and ordinal.

A head bundles everything that differs between the three: the output layer, the loss, and the conversion of
its outputs to probabilities. All heads receive the same three-class labels, and the last probability column
is always P(OMI), so their results can be compared directly.
"""

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from omi_ecg.data.labels import N_CLASSES, OMI_CLASS
from omi_ecg.models.losses import binary_focal_loss, categorical_focal_loss, coral_focal_loss


class BinaryHead(nn.Module):
    """OMI against everything else."""

    def __init__(self, n_features, **loss_options):
        super().__init__()
        self.linear = nn.Linear(n_features, 1)
        self.loss_options = loss_options

    def forward(self, features):
        return self.linear(features)

    def loss(self, logits, classes):
        return binary_focal_loss(logits.squeeze(1), (classes == OMI_CLASS).float(), **self.loss_options)

    def probabilities(self, logits):
        """Columns: not OMI, OMI."""
        omi = torch.sigmoid(logits)
        return torch.cat([1 - omi, omi], dim=1)


class CategoricalHead(nn.Module):
    """Three classes without an order (softmax)."""

    def __init__(self, n_features, **loss_options):
        super().__init__()
        self.linear = nn.Linear(n_features, N_CLASSES)
        self.loss_options = loss_options

    def forward(self, features):
        return self.linear(features)

    def loss(self, logits, classes):
        return categorical_focal_loss(logits, classes, **self.loss_options)

    def probabilities(self, logits):
        return torch.softmax(logits, dim=1)


class OrdinalHead(nn.Module):
    """Three ordered classes (CORAL; Cao, Mirjalili and Raschka, 2020).

    One shared weight vector and one bias per threshold. Output k is the logit of P(class > k).
    """

    def __init__(self, n_features, **loss_options):
        super().__init__()
        self.linear = nn.Linear(n_features, 1, bias=False)
        self.thresholds = nn.Parameter(torch.arange(N_CLASSES - 1, 0, -1).float() / (N_CLASSES - 1))
        self.loss_options = loss_options

    def forward(self, features):
        return self.linear(features) + self.thresholds

    def loss(self, logits, classes):
        levels = (classes.unsqueeze(1) > torch.arange(N_CLASSES - 1, device=classes.device)).float()
        return coral_focal_loss(logits, levels, **self.loss_options)

    def probabilities(self, logits):
        above = F.pad(torch.sigmoid(logits), (1, 0), value=1.0)  # P(class > -1) = 1
        return above - F.pad(above[:, 1:], (0, 1), value=0.0)


def use_balanced_class_weights(head, classes):
    """Replace `class_weights: balanced` by weights inversely proportional to the prevalence of each class.

    `classes` are the three-class labels of the ECGs the model trains on. The weight of class c is
    N / (K * N_c), as `class_weight="balanced"` in scikit-learn: N ECGs, N_c of them in class c, and K classes.
    The binary head has two classes, not OMI and OMI. Returns the weights, or None if the head has no
    balanced weights.
    """
    if not isinstance(head.loss_options.get("class_weights"), str):
        return None
    if head.loss_options["class_weights"] != "balanced":
        raise ValueError(f"class_weights must be a list of numbers or 'balanced', not "
                         f"'{head.loss_options['class_weights']}'")
    classes = np.asarray(classes)
    if isinstance(head, BinaryHead):
        classes, n_classes = (classes == OMI_CLASS).astype(int), 2
    elif isinstance(head, CategoricalHead):
        n_classes = N_CLASSES
    else:
        raise ValueError("class_weights: balanced is only for the binary and categorical heads")
    counts = np.bincount(classes, minlength=n_classes)
    if not counts.all():
        raise ValueError(f"Cannot balance the classes: the training ECGs per class are {counts.tolist()}")
    weights = (len(classes) / (n_classes * counts)).tolist()
    head.loss_options["class_weights"] = weights
    return weights
