"""A classifier is a backbone followed by a head. Any backbone works with any head."""

import torch
from torch import nn

from omi_ecg.models.ecgfounder import ECGFounder
from omi_ecg.models.heads import BinaryHead, CategoricalHead, OrdinalHead, RegressionHead
from omi_ecg.models.inceptiontime import InceptionTime

BACKBONES = {"ecgfounder": ECGFounder, "inceptiontime": InceptionTime}
HEADS = {"binary": BinaryHead, "categorical": CategoricalHead, "ordinal": OrdinalHead, "regression": RegressionHead}


class ECGClassifier(nn.Module):
    """Backbone and head, optionally with troponin added to the output of the head (late fusion)."""

    def __init__(self, backbone, head, troponin=None):
        super().__init__()
        self.backbone = backbone
        self.head = head
        self.troponin = troponin

    def forward(self, ecgs, troponin=None):
        outputs = self.head(self.backbone(ecgs))
        if self.troponin is None:
            return outputs
        if troponin is None:
            raise ValueError("This model also needs troponin values")
        return outputs + self.troponin(troponin)


class TroponinFusion(nn.Module):
    """A learned function of troponin, added to the output of the head.

    For the ordinal and binary heads this shifts the shared logit, so a higher troponin can move an ECG towards
    OMI. Input per ECG: measured value, predicted value, measured flag (see `omi_ecg.data.troponin`). The
    network sees the measured value when there is one, otherwise the prediction, together with the flag, so it
    can trust the two differently.

    dropout: during training, the share of measured values that are replaced by the prediction, so the model
    also learns to use predictions for ECGs like those that have a measured value. `omi-ecg troponin` keeps the
    troponin model's patients out of the classifier's training data, so these predictions are as good as those for
    new ECGs.
    """

    def __init__(self, n_outputs, hidden=16, dropout=0.0):
        super().__init__()
        self.network = nn.Sequential(nn.Linear(2, hidden), nn.ReLU(), nn.Linear(hidden, n_outputs))
        self.dropout = dropout

    def forward(self, inputs):
        measured, predicted, flag = inputs.unbind(1)
        if self.training and self.dropout:
            flag = flag * (torch.rand_like(flag) >= self.dropout)
        value = torch.where(flag > 0, measured, predicted)
        return self.network(torch.stack([value, flag], dim=1))


def build_model(model_config, head_config, n_leads=12, troponin=None):
    """Build a classifier. `name` selects the class; the other keys are passed on as its arguments.

    troponin: the `troponin` section of the config. With a `column`, the model also takes troponin values.
    """
    backbone_options, head_options = dict(model_config), dict(head_config)
    backbone = BACKBONES[backbone_options.pop("name")](n_leads=n_leads, **backbone_options)
    head = HEADS[head_options.pop("name")](backbone.n_features, **head_options)
    fusion = None
    if troponin and troponin["column"]:
        if isinstance(head, RegressionHead):
            raise ValueError("Troponin fusion needs a classification head")
        fusion = TroponinFusion(head.linear.out_features, dropout=troponin["dropout"])
    return ECGClassifier(backbone, head, fusion)


def load_weights(model, path):
    """Load trained weights, including `final_model.pth` files saved before the repository was restructured."""
    state = torch.load(path, map_location="cpu", weights_only=True)
    if "dense.coral_bias" in state:
        renamed = {f"backbone.{key}": value for key, value in state.items()
                   if not key.startswith("dense.") and "bn" not in key}
        renamed["head.linear.weight"] = state["dense.coral_weights.weight"]
        renamed["head.thresholds"] = state["dense.coral_bias"]
        state = renamed
    model.load_state_dict(state)
    return model
