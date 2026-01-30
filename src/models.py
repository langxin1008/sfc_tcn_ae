from typing import Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class Chomp1d(nn.Module):
    """Remove trailing padding for causal convolutions."""

    def __init__(self, chomp_size: int):
        super().__init__()
        self.chomp_size = chomp_size

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.chomp_size == 0:
            return x
        return x[:, :, :-self.chomp_size]


class TemporalBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, kernel_size: int, dilation: int, dropout: float):
        super().__init__()
        padding = (kernel_size - 1) * dilation

        self.conv1 = nn.Conv1d(in_ch, out_ch, kernel_size,
                               padding=padding, dilation=dilation)
        self.chomp1 = Chomp1d(padding)
        self.relu1 = nn.ReLU()
        self.drop1 = nn.Dropout(dropout)

        self.conv2 = nn.Conv1d(out_ch, out_ch, kernel_size,
                               padding=padding, dilation=dilation)
        self.chomp2 = Chomp1d(padding)
        self.relu2 = nn.ReLU()
        self.drop2 = nn.Dropout(dropout)

        self.downsample = nn.Conv1d(in_ch, out_ch, 1) if in_ch != out_ch else None
        self.final_relu = nn.ReLU()

        # Weight norm often used in TCN; optional.
        # nn.utils.weight_norm(self.conv1)
        # nn.utils.weight_norm(self.conv2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.conv1(x)
        y = self.chomp1(y)
        y = self.relu1(y)
        y = self.drop1(y)

        y = self.conv2(y)
        y = self.chomp2(y)
        y = self.relu2(y)
        y = self.drop2(y)

        res = x if self.downsample is None else self.downsample(x)
        return self.final_relu(y + res)


class TCN(nn.Module):
    def __init__(self, in_ch: int, hidden: int, levels: int, kernel_size: int, dropout: float):
        super().__init__()
        layers = []
        ch_in = in_ch
        for i in range(levels):
            dilation = 2 ** i
            ch_out = hidden
            layers.append(TemporalBlock(ch_in, ch_out, kernel_size, dilation, dropout))
            ch_in = ch_out
        self.network = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.network(x)


class TCNAutoEncoder(nn.Module):
    """A lightweight TCN Autoencoder that preserves sequence length."""

    def __init__(self, channels: int, hidden: int, levels: int, kernel_size: int, dropout: float):
        super().__init__()
        self.encoder_tcn = TCN(channels, hidden, levels, kernel_size, dropout)
        self.enc_proj = nn.Conv1d(hidden, hidden, 1)

        self.decoder_tcn = TCN(hidden, hidden, levels, kernel_size, dropout)
        self.dec_proj = nn.Conv1d(hidden, channels, 1)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        # x: (B, C, L)
        z = self.encoder_tcn(x)
        z = self.enc_proj(z)
        y = self.decoder_tcn(z)
        y = self.dec_proj(y)
        return y, z
