"""ECGFounder backbone: a 1-D RegNet-style network pre-trained on a large ECG database.

Based on Net1D by Shenda Hong (2020). Batch normalisation and dropout are left out because the published
ECGFounder weights were trained without them. Layer names match the checkpoint.
"""

from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn


class SamePadConv1d(nn.Module):
    """Convolution with "same" padding that also works with stride > 1."""

    def __init__(self, in_channels, out_channels, kernel_size, stride=1, groups=1):
        super().__init__()
        self.kernel_size = kernel_size
        self.stride = stride
        self.conv = nn.Conv1d(in_channels, out_channels, kernel_size, stride=stride, groups=groups)

    def forward(self, x):
        length = x.shape[-1]
        out_length = (length + self.stride - 1) // self.stride
        padding = max(0, (out_length - 1) * self.stride + self.kernel_size - length)
        return self.conv(F.pad(x, (padding // 2, padding - padding // 2)))


class Block(nn.Module):
    """Bottleneck block (1 -> k -> 1 convolutions) with squeeze-and-excitation and a residual connection."""

    def __init__(self, in_channels, out_channels, kernel_size, stride, groups, is_first):
        super().__init__()
        self.extra_channels = out_channels - in_channels
        self.stride = stride
        self.is_first = is_first
        self.conv1 = SamePadConv1d(in_channels, out_channels, 1)
        self.conv2 = SamePadConv1d(out_channels, out_channels, kernel_size, stride, groups)
        self.conv3 = SamePadConv1d(out_channels, out_channels, 1)
        self.se_fc1 = nn.Linear(out_channels, out_channels // 2)
        self.se_fc2 = nn.Linear(out_channels // 2, out_channels)

    def forward(self, x):
        out = self.conv1(x if self.is_first else F.silu(x))
        out = self.conv2(F.silu(out))
        out = self.conv3(F.silu(out))
        weights = torch.sigmoid(self.se_fc2(F.silu(self.se_fc1(out.mean(-1)))))
        return out * weights.unsqueeze(-1) + self._shortcut(x)

    def _shortcut(self, x):
        if self.stride > 1:
            padding = self.stride - 1
            x = F.max_pool1d(F.pad(x, (padding // 2, padding - padding // 2)), self.stride)
        if self.extra_channels:  # new channels are filled with zeros
            before = self.extra_channels // 2
            x = F.pad(x, (0, 0, before, self.extra_channels - before))
        return x


class Stage(nn.Module):
    """A sequence of blocks; the first one halves the length of the signal."""

    def __init__(self, in_channels, out_channels, n_blocks, kernel_size, stride, group_width, is_first):
        super().__init__()
        self.block_list = nn.ModuleList(
            Block(in_channels if i == 0 else out_channels, out_channels, kernel_size,
                  stride if i == 0 else 1, out_channels // group_width, is_first and i == 0)
            for i in range(n_blocks))

    def forward(self, x):
        for block in self.block_list:
            x = block(x)
        return x


class ECGFounder(nn.Module):
    """Maps ECGs (batch, leads, samples) to feature vectors (batch, n_features)."""

    def __init__(self, n_leads=12, pretrained=None, base_filters=64, filters=(64, 160, 160, 400, 400, 1024, 1024),
                 blocks=(2, 2, 2, 3, 3, 4, 4), kernel_size=16, stride=2, group_width=16):
        super().__init__()
        self.first_conv = SamePadConv1d(n_leads, base_filters, kernel_size, stride=2)
        inputs = [base_filters, *filters[:-1]]
        self.stage_list = nn.ModuleList(
            Stage(n_in, n_out, n_blocks, kernel_size, stride, group_width, is_first=i == 0)
            for i, (n_in, n_out, n_blocks) in enumerate(zip(inputs, filters, blocks, strict=True)))
        self.n_features = filters[-1]
        if pretrained is not None:
            self.load_pretrained(pretrained)

    def forward(self, x):
        x = F.silu(self.first_conv(x))
        for stage in self.stage_list:
            x = stage(x)
        return x.mean(-1)

    def load_pretrained(self, path):
        """Load the published weights. The original classifier and unused normalisation layers are skipped."""
        if not Path(path).is_file():
            raise FileNotFoundError(f"ECGFounder weights not found: {path}. Set model.pretrained to the checkpoint.")
        checkpoint = torch.load(path, map_location="cpu", weights_only=False)
        state = checkpoint.get("state_dict", checkpoint)
        self.load_state_dict({key: value for key, value in state.items()
                              if not key.startswith("dense.") and "bn" not in key})
