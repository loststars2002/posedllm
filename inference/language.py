"""Learned pose-conditioned token scores for the two masked-text tasks."""

import torch
from torch import nn
import torch.nn.functional as F


class CaptionPrior(nn.Module):
    def __init__(self, n):
        super().__init__()
        self.register_buffer("vocab", torch.zeros(n, dtype=torch.long))
        self.register_buffer("mean", torch.zeros(2, 216))
        self.register_buffer("scale", torch.ones(2, 216))
        self.enc = nn.Sequential(
            nn.Linear(216, 1536),
            nn.LayerNorm(1536),
            nn.GELU(),
            nn.Linear(1536, 2048),
            nn.LayerNorm(2048),
            nn.GELU(),
            nn.Linear(2048, 160 * 96),
        )
        self.proj = nn.Sequential(nn.LayerNorm(96), nn.Linear(96, n))

    def encode(self, x, t):
        x = x.view(len(x), -1)
        x = F.pad(x, (0, 144 - x.shape[1]))
        x = torch.cat([x, x[:, 72:] - x[:, :72]], 1)
        return ((x - self.mean[t]) * self.scale[t]).clamp(-6, 6)

    def forward(self, x, t):
        with torch.autocast("cuda", torch.bfloat16):
            z = self.enc(self.encode(x, t)).reshape(-1, 160, 96)
            return self.proj(z).float()
