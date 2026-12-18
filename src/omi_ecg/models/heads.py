"""Classification heads: binary, categorical and ordinal, and a regression head for troponin.

A head bundles everything that differs between the three: the output layer, the loss, and the conversion of
its outputs to probabilities. All heads receive the same three-class labels, and the last probability column
is always P(OMI), so their results can be compared directly.
"""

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


class RegressionHead(nn.Module):
    """One number per ECG, such as log troponin. Huber loss; ECGs without a target (NaN) are ignored."""

    def __init__(self, n_features, huber_delta=1.0):
        super().__init__()
        self.linear = nn.Linear(n_features, 1)
        self.huber_delta = huber_delta

    def forward(self, features):
        return self.linear(features)

    def loss(self, outputs, targets):
        known = torch.isfinite(targets)
        return F.huber_loss(outputs.squeeze(1)[known], targets[known].float(), delta=self.huber_delta)

    def probabilities(self, outputs):
        """The predicted value itself, so `predict` works for this head too."""
        return outputs
