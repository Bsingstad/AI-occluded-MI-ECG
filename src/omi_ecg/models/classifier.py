"""A classifier is a backbone followed by a head. Any backbone works with any head."""

import torch
from torch import nn

from omi_ecg.models.ecgfounder import ECGFounder
from omi_ecg.models.heads import BinaryHead, CategoricalHead, OrdinalHead
from omi_ecg.models.inceptiontime import InceptionTime

BACKBONES = {"ecgfounder": ECGFounder, "inceptiontime": InceptionTime}
HEADS = {"binary": BinaryHead, "categorical": CategoricalHead, "ordinal": OrdinalHead}


class ECGClassifier(nn.Module):
    def __init__(self, backbone, head):
        super().__init__()
        self.backbone = backbone
        self.head = head

    def forward(self, ecgs):
        return self.head(self.backbone(ecgs))


def build_model(model_config, head_config, n_leads=12):
    """Build a classifier. `name` selects the class; the other keys are passed on as its arguments."""
    backbone_options, head_options = dict(model_config), dict(head_config)
    backbone = BACKBONES[backbone_options.pop("name")](n_leads=n_leads, **backbone_options)
    head = HEADS[head_options.pop("name")](backbone.n_features, **head_options)
    return ECGClassifier(backbone, head)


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
