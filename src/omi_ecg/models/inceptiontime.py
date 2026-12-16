"""InceptionTime backbone (Ismail Fawaz et al., 2020), trained from scratch.

PyTorch version of the Keras model used earlier in this project. Initialisation and batch normalisation use
the Keras defaults, so the network starts and behaves like the original.
"""

import torch
import torch.nn.functional as F
from torch import nn


def batch_norm(channels):
    return nn.BatchNorm1d(channels, eps=1e-3, momentum=0.01)  # Keras defaults


class InceptionModule(nn.Module):
    """Parallel convolutions with different kernel sizes plus a max-pooling branch."""

    def __init__(self, in_channels, n_filters, bottleneck_size, kernel_size, n_kernels=3):
        super().__init__()
        self.bottleneck = nn.Conv1d(in_channels, bottleneck_size, 1, bias=False)
        self.convolutions = nn.ModuleList(
            nn.Conv1d(bottleneck_size, n_filters, kernel_size // 2**i, padding="same", bias=False)
            for i in range(n_kernels))
        self.pool_convolution = nn.Conv1d(in_channels, n_filters, 1, bias=False)
        self.norm = batch_norm(n_filters * (n_kernels + 1))

    def forward(self, x):
        reduced = self.bottleneck(x)
        branches = [convolution(reduced) for convolution in self.convolutions]
        branches.append(self.pool_convolution(F.max_pool1d(x, 3, stride=1, padding=1)))
        return F.relu(self.norm(torch.cat(branches, dim=1)))


class Shortcut(nn.Module):
    """Residual connection across three inception modules."""

    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.convolution = nn.Conv1d(in_channels, out_channels, 1, bias=False)
        self.norm = batch_norm(out_channels)

    def forward(self, earlier, x):
        return F.relu(self.norm(self.convolution(earlier)) + x)


class InceptionTime(nn.Module):
    """Maps ECGs (batch, leads, samples) to feature vectors (batch, n_features)."""

    def __init__(self, n_leads=12, depth=6, n_filters=32, bottleneck_size=32, kernel_size=41, stem_channels=64):
        super().__init__()
        self.stem = nn.Conv1d(n_leads, stem_channels, kernel_size=4, stride=4)  # shortens the signal 4 times
        self.stem_norm = nn.LayerNorm(stem_channels, eps=1e-6)
        self.n_features = 4 * n_filters
        inputs = [stem_channels] + [self.n_features] * (depth - 1)
        self.inception_modules = nn.ModuleList(
            InceptionModule(n_in, n_filters, bottleneck_size, kernel_size) for n_in in inputs)
        self.shortcuts = nn.ModuleList(
            Shortcut(stem_channels if i == 0 else self.n_features, self.n_features) for i in range(depth // 3))
        self.apply(_keras_initialisation)

    def forward(self, x):
        x = self.stem_norm(self.stem(x).transpose(1, 2)).transpose(1, 2)
        earlier = x
        for i, module in enumerate(self.inception_modules):
            x = module(x)
            if i % 3 == 2:
                x = earlier = self.shortcuts[i // 3](earlier, x)
        return x.mean(-1)


def _keras_initialisation(module):
    if isinstance(module, nn.Conv1d):
        nn.init.xavier_uniform_(module.weight)
        if module.bias is not None:
            nn.init.zeros_(module.bias)
