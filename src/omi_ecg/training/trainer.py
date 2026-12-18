"""The training loop used for every model."""

import math
import random

import numpy as np
import torch
from tqdm import tqdm

from omi_ecg.training.optimizers import AdamMuon


class TrainingDiverged(RuntimeError):
    """The loss became NaN or infinite."""


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)  # also seeds CUDA
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def get_device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def fit(model, loader, optimizer_config, training_config, on_epoch_end=None):
    """Train in stages, as described by `training.stages` in the config.

    The head is always trained. Each stage adds backbone layers whose name contains one of the `unfreeze`
    words ("all" = the whole backbone) and lowers the learning rate by `stage_lr_decay`. Layers stay
    unfrozen in later stages. `on_epoch_end(epoch, values)` is called after every epoch.
    """
    device = next(model.parameters()).device
    model.backbone.requires_grad_(False)
    epoch = 0
    for stage_index, stage in enumerate(training_config["stages"]):
        _unfreeze(model.backbone, stage["unfreeze"])
        trainable = [parameter for parameter in model.parameters() if parameter.requires_grad]
        optimizer = AdamMuon(trainable, **optimizer_config)
        stage_factor = training_config["stage_lr_decay"] ** stage_index
        n_steps = stage["epochs"] * len(loader)
        print(f"Stage {stage_index + 1}: {sum(p.numel() for p in trainable):,} trainable parameters")

        step = 0
        for _ in range(stage["epochs"]):
            epoch += 1
            model.train()
            total_loss = 0.0
            for inputs, targets in tqdm(loader, desc=f"Epoch {epoch}", leave=False):
                factor = stage_factor * _schedule(training_config["lr_schedule"], step / n_steps)
                optimizer.set_lr_factor(factor)
                loss = model.head.loss(_forward(model, inputs, device), targets.to(device))
                optimizer.zero_grad()
                loss.backward()
                if training_config["grad_clip"]:
                    torch.nn.utils.clip_grad_norm_(trainable, training_config["grad_clip"])
                optimizer.step()
                total_loss += loss.item()
                step += 1
            mean_loss = total_loss / len(loader)
            if not math.isfinite(mean_loss):
                raise TrainingDiverged(f"Loss is {mean_loss} in epoch {epoch}. Try a lower optimizer.lr.")
            if on_epoch_end:
                on_epoch_end(epoch, {"train/loss": mean_loss, "train/lr_factor": factor})


def _forward(model, inputs, device):
    """`inputs` is a batch of ECGs, or a pair (ECGs, troponin values) for a fusion model."""
    if isinstance(inputs, list | tuple):
        return model(*(tensor.to(device) for tensor in inputs))
    return model(inputs.to(device))


def _ecgs_only(inputs):
    return inputs[0] if isinstance(inputs, list | tuple) else inputs


def _unfreeze(backbone, words):
    for name, parameter in backbone.named_parameters():
        if words == "all" or any(word in name for word in words):
            parameter.requires_grad = True


def _schedule(name, progress):
    if name == "constant":
        return 1.0
    if name == "cosine":
        return 0.5 * (1 + math.cos(math.pi * progress))
    raise ValueError(f"Unknown training.lr_schedule: {name}")


@torch.no_grad()
def predict(model, loader):
    """Class probabilities for every ECG, in the order of the loader."""
    device = next(model.parameters()).device
    model.eval()
    return torch.cat([model.head.probabilities(_forward(model, inputs, device)).cpu() for inputs, _ in loader]).numpy()


@torch.no_grad()
def extract_features(model, loader):
    """Backbone features for every ECG, in the order of the loader."""
    device = next(model.parameters()).device
    model.eval()
    return torch.cat([model.backbone(_ecgs_only(inputs).to(device)).cpu() for inputs, _ in loader]).numpy()
