"""Muon for weight matrices combined with Adam for biases and other vectors."""

import torch


def orthogonalise(matrix, steps=5, eps=1e-7):
    """Approximate the nearest orthogonal matrix with Newton-Schulz iterations."""
    a, b, c = 3.4445, -4.7750, 2.0315
    x = matrix.bfloat16()
    x /= x.norm() + eps
    tall = matrix.size(0) > matrix.size(1)
    if tall:
        x = x.T
    for _ in range(steps):
        gram = x @ x.T
        x = a * x + (b * gram + c * gram @ gram) @ x
    return x.T if tall else x


class Muon(torch.optim.Optimizer):
    """Momentum with an orthogonalised update, for parameters with two or more dimensions.

    `rescale` multiplies the update by sqrt(longest side). The Keras version used for InceptionTime did
    this; the ECGFounder version did not. Learning rates are only comparable within the same setting.
    """

    def __init__(self, params, lr, momentum, rescale):
        super().__init__(params, {"lr": lr, "momentum": momentum, "rescale": rescale})

    @torch.no_grad()
    def step(self):
        for group in self.param_groups:
            for parameter in group["params"]:
                if parameter.grad is None:
                    continue
                gradient = parameter.grad
                state = self.state[parameter]
                if not state:
                    state["momentum"] = torch.zeros_like(gradient)
                state["momentum"].mul_(group["momentum"]).add_(gradient)
                update = gradient.add(state["momentum"], alpha=group["momentum"])
                matrix = update.reshape(len(update), -1)
                scale = max(matrix.shape) ** 0.5 if group["rescale"] else 1.0
                parameter.add_(orthogonalise(matrix).view_as(parameter), alpha=-group["lr"] * scale)


class AdamMuon:
    """Muon for matrices and Adam for vectors. `vector_lr` defaults to `lr`."""

    def __init__(self, params, lr, vector_lr=None, momentum=0.95, betas=(0.9, 0.999), rescale=False):
        params = list(params)
        self.optimizers = [
            Muon([p for p in params if p.ndim > 1], lr, momentum, rescale),
            torch.optim.Adam([p for p in params if p.ndim <= 1], vector_lr or lr, tuple(betas)),
        ]
        self.initial_lrs = [optimizer.param_groups[0]["lr"] for optimizer in self.optimizers]

    def set_lr_factor(self, factor):
        for optimizer, initial_lr in zip(self.optimizers, self.initial_lrs, strict=True):
            optimizer.param_groups[0]["lr"] = initial_lr * factor

    def zero_grad(self):
        for optimizer in self.optimizers:
            optimizer.zero_grad()

    def step(self):
        for optimizer in self.optimizers:
            optimizer.step()
