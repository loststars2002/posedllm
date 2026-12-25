"""Shared pose decoder correction for text-conditioned generation and SMPL edits."""

import torch
from torch import nn
import torch.nn.functional as F


class PoseResidual(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("center", torch.zeros(3, 4096))
        self.register_buffer("scale", torch.ones(3, 4096))
        self.register_buffer("white", torch.eye(4096))
        self.register_buffer("gain", torch.ones(3, 144))
        self.register_buffer("ctx_center", torch.zeros(3, 336))
        self.register_buffer("ctx_scale", torch.ones(3, 336))
        self.net = nn.Sequential(
            nn.Linear(4432, 3072),
            nn.LayerNorm(3072),
            nn.GELU(),
            nn.Linear(3072, 3072),
            nn.LayerNorm(3072),
            nn.GELU(),
            nn.Linear(3072, 144),
        )

    def features(self, h, i, context):
        with torch.autocast("cuda", enabled=False):
            x = ((h.float() - self.center[i]) * self.scale[i]).clamp(-6, 6)
            z = F.normalize(x @ self.white, dim=-1) * 64.0
            aux = ((context.float() - self.ctx_center[i]) * self.ctx_scale[i]).clamp(
                -6.0, 6.0
            )
            return torch.cat([z, aux], 1)

    def forward(self, h, i, context):
        z = self.features(h, i, context)
        with torch.autocast("cuda", torch.bfloat16):
            return self.net(z).float() * self.gain[i]
